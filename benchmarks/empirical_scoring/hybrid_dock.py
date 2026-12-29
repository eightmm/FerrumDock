"""Matched selection vs diverse8 CUDA run or sealed replay on Panel v2."""
import argparse
import csv
import json
from pathlib import Path

from ensemble64 import ROOT, SEEDS, evaluate, tasks, require
from conf33 import launch, read, sha, save
import fdprep_diversity as hy


def plan_for(local, root, selection, split, policy='hybrid8'):
    manifest = ROOT/'benchmarks/panel_v2/manifest.json'
    meta = read(manifest)['targets']
    ids = {t for t, v in meta.items() if v['split']==split}
    receipt = read(selection/'receipt.json')
    require(sha(selection/'targets.csv')==receipt['targets'] and sha(Path(hy.__file__))==receipt['selector'],
            'changed selector or output')
    if policy=='pareto8':
        require(receipt['analysis']==sha(Path(__file__).with_name('start_diversity.py')), 'selector drift')
    with (selection/'targets.csv').open() as stream:
        rows = [r for r in csv.DictReader(stream) if r['policy']==policy and r['split']==split]
    require(len(rows)==len(ids) and {r['target'] for r in rows}==ids, 'invalid selection coverage')
    picks = {r['target']:list(map(int,r['indices'].split(';'))) for r in rows}
    folder, primary = ('expand1','gpu2') if split=='dev' else ('expand-held1','gpu1')
    prepared, flags = {}, None
    for name in (primary,'hgpu1'):
        source = root/folder/name
        require(sha(source/'plan.json')==receipt['inputs'][f'{folder}/{name}']==read(source/'all.seal.json')['plan'],
                'changed input plan')
        plan = read(source/'plan.json')
        require(plan['seeds']==SEEDS and plan['panel']==sha(manifest) and plan['binary']==sha(local/'panel-ms3/fd')
                and (flags is None or flags==plan['flags']), 'protocol drift')
        flags = plan['flags']
        for t, v in plan['prepared'].items():
            require(t in ids and t not in prepared, 'invalid target')
            base = local/'panel_v2/targets'/t
            require(Path(v['receptor'])==base/'receptor.fdmol' and Path(v['box'])==base/'box.json', 'path drift')
            for f in ('receptor.fdmol','ligand.fdmol','box.json','ligand.pdbqt','receptor.pdbqt'):
                require(sha(base/f)==meta[t]['files'][f]['sha256'], 'input drift')
            indices = picks[t]
            require(0<len(indices)==len(set(indices))==len(set(v['arms']['diverse8'])) and indices[0]==0,
                    'invalid hybrid selection')
            v['arms'] = {'diverse8':v['arms']['diverse8'],policy:[indices[i%len(indices)] for i in range(8)]}
            for i in set(indices+v['arms']['diverse8']):
                require(0<=i<len(v['selected']), 'invalid index')
                c = v['selected'][i]
                require(sha(Path(c['path']))==c['receipt']['fdmol_sha256'] and
                        sha(Path(c['path']).with_suffix('.pdbqt'))==c['receipt']['pdbqt_sha256'], 'ligand drift')
            prepared[t] = v
    require(set(prepared)==ids, 'incomplete split')
    return dict(prepared=prepared, binary=plan['binary'], panel=plan['panel'], flags=flags, seeds=SEEDS,
                split=split, roster=len(ids), coverage=receipt['targets'], selector=receipt['analysis'] if policy=='pareto8' else receipt['selector'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('local','root','selection','out'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--split', required=True, choices=('dev','held_out'))
    parser.add_argument('--replay', type=Path)
    parser.add_argument('--policy', choices=('hybrid8','pareto8'), default='hybrid8')
    args = parser.parse_args()
    local = args.local.resolve()
    plan = plan_for(local,args.root,args.selection,args.split,args.policy)
    args.out.mkdir()
    if args.replay:
        require(plan==read(args.replay/'plan.json'), 'changed plan')
    else:
        (args.out/'coverage.csv').write_bytes((args.selection/'targets.csv').read_bytes())
        (args.out/'plan.json').write_text(json.dumps(plan,allow_nan=False))
        launch(local/'panel-ms3/fd',args.out,plan,list(tasks(plan)))
    evaluate(local,args.replay or args.out,destination=args.out,comparison=args.policy)
