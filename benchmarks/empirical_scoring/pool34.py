"""Q34/Q36 blind pooling and a separately invoked reference evaluator."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from frozen24 import CORE, features, read, sha
from screen32 import load, save
from strain33 import graph

BLOCKS = ('pilot1','rest1','pb1')
BASE = 'i0_e0_v0_d0'
FIELDS = ('chains_completed','mc_proposals_completed','total_evaluations')


def agreement(xyz, permutations):
    """Unaligned, receptor-frame neighbors. Voting includes the 2 Å surface;
    suppression excludes the surface, as in conf33.select.
    """
    n, atoms, dim = xyz.shape
    if dim != 3 or not atoms or not np.isfinite(xyz).all():
        raise ValueError('invalid heavy coordinates')
    flat = xyz.reshape(n,-1)
    direct = cdist(flat,flat,'sqeuclidean') / atoms
    symmetric = direct.copy()
    for perm in permutations:
        if not np.array_equal(np.sort(perm),np.arange(atoms)):
            raise ValueError('invalid heavy permutation')
        if np.array_equal(perm,np.arange(atoms)):
            continue
        other = np.ascontiguousarray(xyz[:,perm,:]).reshape(n,-1)
        np.minimum(symmetric,cdist(flat,other,'sqeuclidean')/atoms,out=symmetric)
    return direct,symmetric


def votes(squared, streams):
    unique = np.unique(streams)
    if len(unique)<2:
        raise ValueError('need distinct streams')
    count = np.zeros(len(streams))
    for s in unique:
        count += (streams!=s) & np.any(squared[:,streams==s]<=4.,axis=1)
    return count/(len(unique)-1)


def greedy(key, distance):
    chosen = []
    blocked = np.zeros(len(key),dtype=bool)
    for i in np.argsort(key,kind='stable'):
        if not blocked[i]:
            chosen.append(int(i))
            blocked |= distance[i]<4.
            if len(chosen)==9:
                break
    return chosen


def policies(xyz, perms, streams, score, intra, input_energy, baseline_only=False):
    direct,sym = agreement(xyz,() if baseline_only else perms)
    if baseline_only:
        yield BASE,greedy(score,direct)
        return
    floor = np.empty_like(intra)
    for s in np.unique(streams):
        floor[streams==s] = intra[streams==s].min()
    offset = .15*np.tanh((input_energy-input_energy.min())/5.)
    support = [0.,votes(direct,streams),votes(sym,streams)]
    for i,e,v in itertools.product(range(2),range(2),range(3)):
        key = score-i*floor+e*offset-.30*support[v]
        for d,distance in enumerate((direct,sym)):
            yield f'i{i}_e{e}_v{v}_d{d}',greedy(key,distance)


def validate_width(m, size, allow_underfill):
    if allow_underfill:
        # Q33 G1 records five empirical evaluations per admitted candidate.
        if (';pool=20;' not in m['configuration']['empirical_policy'] or not 0<size<=20 or
                m['effort']['empirical_evaluations']!=5*size):
            raise ValueError('invalid empirical pool or effort')
    elif size!=20:
        raise ValueError('expected full 20-candidate pool')


def stream(root,seal,key,conf,seed,*,chains=256,allow_underfill=False):
    folder = root/'all/tasks'/key
    assert [sha(folder/file) for file in ('manifest.json','empirical_pool.json')]==seal['hashes'][key]
    m = read(folder/'manifest.json')
    pool = read(folder/'empirical_pool.json')
    assert m['configuration']['seed']==seed and m['configuration']['exhaustiveness']==chains
    assert m['status']=='completed' and m['inputs']['ligand']['fdmol_sha256']==conf['receipt']['fdmol_sha256']
    assert pool['pose_ranking']=='empirical-core-v1' and not pool['pb_clash_polish']
    serials = pool['heavy_serials']
    assert len(set(serials))==len(serials)==len(conf['serials']) and set(serials)==set(conf['serials'])
    mapping = [serials.index(s) for s in conf['serials']]
    raw = pool['candidates']
    validate_width(m,len(raw),allow_underfill)
    assert all(a['feasible'] and not a['polished'] for a in raw)
    ids = [a['candidate_id'] for a in raw]
    assert len(set(ids))==len(raw)
    x,order = features(raw)
    native = [v['candidate_id'] for v in m['poses']]
    assert [ids[i] for i in order[:len(native)]]==native
    score = np.add.accumulate(x*CORE,axis=1)[:,-1]
    xyz = np.array([a['heavy_coords'] for a in raw])[:,mapping,:]
    assert np.isfinite(xyz).all()
    return xyz,score,x[:,1],ids,native,m['effort'],m['inputs']['receptor']['fdmol_sha256']


def references(local,block,t,meta,mol,perms):
    if block=='pb1':
        from pbconf33 import references as pb_reference
        return pb_reference(local,t,mol)
    from run_panel_v2_gpu_ablation import load_heavy_crystal
    p = local/'panel_v2/targets'/t/'crystal_ligand_heavy.json'
    panel = read(Path('benchmarks/panel_v2/manifest.json'))['targets']
    assert sha(p)==panel[t]['files'][p.name]['sha256']
    serials,ref,elements,_ = load_heavy_crystal(p)
    indices = [serials.index(i) for i in meta['source_serials']]
    assert [elements[i].upper() for i in indices]==[a.GetSymbol().upper() for a in mol.GetAtoms() if a.GetAtomicNum()!=1]
    return np.array(ref)[indices][np.asarray(perms)]


def main(local,out,extra=None):
    if not __debug__:
        raise RuntimeError('assertions required')
    out.mkdir()
    rows,offsets = [],[]
    new = read(extra/'all.seal.json') if extra else None
    for block in BLOCKS:
        root = local/'quality33'/block
        old = read(root/'all.seal.json')
        assert sha(root/'plan.json')==old['plan']
        plan = read(root/'plan.json')
        baseline = {(v['target'],int(v['seed']),v['arm']):v for v in load(root/'coverage.csv')}
        for t,meta in plan['prepared'].items():
            mol = graph(meta['smiles'])
            perms = mol.GetSubstructMatches(mol,uniquify=False,useChirality=True,maxMatches=4097)
            assert 0<len(perms)<=4096 and mol.GetNumHeavyAtoms()==mol.GetNumAtoms()
            refs = references(local,block,t,meta,mol,perms)
            for s in range(42,47):
                cache = {}
                arms = {'single':[0]*4,'multi':[0,1,2,3]}
                if extra:
                    arms.update({f'two{a}':[0,a,0,a] for a in (1,2,3)})
                for arm,indices in arms.items():
                    streams = np.repeat(np.arange(4),20)
                    keys = [f'{t}_s{s}_r{j}_c{c}' for j,c in enumerate(indices)]
                    inputs = [meta['selected'][c] for c in indices]
                    for j,(k,conf) in enumerate(zip(keys,inputs)):
                        if k not in cache:
                            source = (root,old) if k in old['hashes'] else (extra,new)
                            cache[k] = stream(*source,k,conf,s+1000*j)
                    xyzs,scores,intras,ids,natives,efforts,recs = zip(*(cache[k] for k in keys))
                    assert len(set(recs))==1 and recs[0]==sha(Path(meta['receptor']))
                    effort = {field:sum(e[field] for e in efforts) for field in FIELDS}
                    assert effort['mc_proposals_completed']==30*effort['chains_completed']
                    xyz,score,intra = map(np.concatenate,(xyzs,scores,intras))
                    energy = np.repeat([c['energy'] for c in inputs],20)
                    assert np.isfinite(energy).all()
                    predictions = list(policies(xyz,perms,streams,score,intra,energy,extra is not None))
                    # Labels enter here only; none are arguments to policies().
                    sq = cdist(xyz.reshape(80,-1),refs.reshape(len(refs),-1),'sqeuclidean')/xyz.shape[1]
                    hit = sq.min(axis=1)<=4.
                    for j,k in enumerate(keys):
                        offsets.append(dict(block=block,target=t,seed=s,arm=arm,stream=j,task=k,conf=indices[j],
                                            input_energy=inputs[j]['energy'],min_intra=min(intras[j]),min_core=min(scores[j]),
                                            pool_hit=int(hit[streams==j].any())))
                    for policy,chosen in predictions:
                        first = chosen[0]
                        j,p = divmod(first,20)
                        cid = ids[j][p]
                        row = dict(block=block,target=t,seed=s,arm=arm,policy=policy,task=keys[j],candidate_id=cid,
                                   native_rank=natives[j].index(cid)+1 if cid in natives[j] else 0,
                                   modes=len(chosen),oracle=int(hit.any()),winner=indices[j],
                                   **{f'top{n}':int(hit[chosen[:n]].any()) for n in (1,3,9)},**effort)
                        if policy==BASE and arm in ('single','multi'):
                            prior = baseline[t,s,arm]
                            for field in ('task','candidate_id','modes','oracle','winner','top1','top3','top9',*FIELDS):
                                assert str(row[field])==prior[field], (t,s,arm,field)
                        rows.append(row)
    assert len(rows)==610*(5 if extra else 48)
    save(out/'trials.csv',rows)
    save(out/'offsets.csv',offsets)
    (out/'seal.json').write_text(json.dumps({k:sha(out/k) for k in ('trials.csv','offsets.csv')}))
    print('verified controls',1220,'predictions',len(rows),'PB2 non-native rank one',sum(r['block']=='pb1' and not r['native_rank'] for r in rows))


if __name__=='__main__':
    main(*(Path(a).resolve() for a in sys.argv[1:]))
