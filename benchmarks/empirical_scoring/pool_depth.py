"""Generation-only prefix pilot. Not a prepared library or a docking benchmark."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import functools
import itertools
import json
from pathlib import Path
import statistics

from ensemble64 import ROOT, require, symmetry
from conf33 import read, save, sha
import fdprep_diversity as hy
import fdprep_state_library as lib
import fdprep_states as states
import fdprep_relax as relax

DEPTHS = (8,16,32,64,128,256,512)


def pilot(roster):
    # Fixed two alphabetically first dev targets per prepared active-torsion band.
    result = []
    for lo, hi in ((0,3),(3,6),(6,9),(9,float('inf'))):
        ids = sorted(t for t, v in roster.items() if lo <= v['selected'][0]['receipt']['torsions'] < hi)
        require(len(ids)>=2,'incomplete development band')
        result.extend(ids[:2])
    return result


def generate(job):
    t, smiles, out = job
    lib.pi.load_backend()
    mol, perms = symmetry(smiles)
    attempts, xyz, energies = [], [], []
    for i in range(max(DEPTHS)):
        seed = 3330+i
        report = relax.attempt()
        row = dict(seed=seed, small_ring=bool(i&2), random_coords=bool(i&1), relaxation=report)
        attempts.append(row)
        try:
            block = states.embed(mol,seed,small_ring=row['small_ring'],random_coords=row['random_coords'])
            block = relax.relax(block,mol,report)
            points = lib._heavy_coords_from_sdf_block(block)
        except (ValueError, RuntimeError) as e:
            row['error'] = str(e)
            continue
        row.update(coords=points, sdf_sha256=lib.pi.sha256(block))
        energies.append(report['energy_after'])
        xyz.append(points)
    (out/f'{t}.json').write_text(json.dumps(attempts,allow_nan=False))
    rmsd = functools.partial(lib.symmetry_rmsd,automorphisms=perms)
    floor = min(energies,default=float('inf'))
    # This fixed reference is for measuring coverage only, never for prefix selection.
    bank = [x for x,e in zip(xyz,energies,strict=True) if e<=floor+hy.WINDOW]
    @functools.lru_cache(maxsize=64)
    def covered(i):
        return {j for j,x in enumerate(bank) if rmsd(xyz[i],x)<=1.0}
    rows = []
    for depth in DEPTHS:
        n = sum('coords' in r for r in attempts[:depth])
        chosen = list(hy.select(mol,energies[:n],xyz[:n],rmsd,8,0.5))
        hits = set().union(*(covered(i) for i in chosen))
        pairs = [rmsd(xyz[i],xyz[j]) for i,j in itertools.combinations(chosen,2)]
        rows.append(dict(target=t,depth=depth,failed=depth-n,selected=len(chosen),
                         reference=len(bank),covered=len(hits),min_rmsd=min(pairs,default=None),
                         energy_gap=min(energies[:n])-floor if n else None))
    return rows


def run(root,out):
    out.mkdir()
    roster, inputs = {}, {}
    panel = ROOT/'benchmarks/panel_v2/manifest.json'
    meta = read(panel)['targets']
    for name in ('gpu2','hgpu1'):
        src = root/'expand1'/name
        inputs[name] = sha(src/'plan.json')
        require(inputs[name]==read(src/'all.seal.json')['plan'],'changed plan')
        plan = read(src/'plan.json')
        require(plan['panel']==sha(panel) and not set(roster).intersection(plan['prepared']),'invalid source')
        roster.update(plan['prepared'])
    require(set(roster)=={t for t,v in meta.items() if v['split']=='dev'},'expected dev only')
    ids = pilot(roster)
    (out/'plan.json').write_text(json.dumps(dict(inputs=inputs,targets=ids,depths=DEPTHS,
        modules={Path(m.__file__).name:sha(Path(m.__file__)) for m in (lib,relax,states,hy)},
        runner=sha(Path(__file__)),versions=lib.pi.PINNED)))
    with ProcessPoolExecutor(8) as workers:
        rows = list(itertools.chain.from_iterable(workers.map(generate,[(t,roster[t]['smiles'],out) for t in ids])))
    save(out/'targets.csv',rows)
    summary = []
    for depth in DEPTHS:
        sub = [r for r in rows if r['depth']==depth]
        require(len(sub)==len(ids) and all(r['reference'] for r in sub),'incomplete depth reference')
        gaps = [r['energy_gap'] for r in sub if r['energy_gap'] is not None]
        summary.append(dict(depth=depth,targets=len(sub),attempts=depth*len(sub),failed=sum(r['failed'] for r in sub),
                            full8=sum(r['selected']==8 for r in sub),total_selected=sum(r['selected'] for r in sub),
                            mean_coverage=statistics.mean(r['covered']/r['reference'] for r in sub),
                            gap_n=len(gaps),median_min_energy_gap=statistics.median(gaps) if gaps else None))
    save(out/'summary.csv',summary)
    (out/'seal.json').write_text(json.dumps({f.name:sha(f) for f in out.iterdir()}))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    run(args.root,args.out)
