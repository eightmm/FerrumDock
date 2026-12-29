"""Matched start-policy contrasts after elite_migration raw replay."""
import argparse
import csv
from pathlib import Path
from cooperative_ensemble import BASE, PANEL, SEEDS, contrast, read, require, save, sha


def compare(root,split,policy,control):
    ids = sorted(t for t,v in read(PANEL)['targets'].items() if v['split']==split)
    earlier = root/(f'spread1-{split}' if control=='spread' else f'migrate-{split}-1')
    current = root/f'cf-{policy}-1-{split}'
    p,q = read(current/'plan.json'),read(earlier/'plan.json')
    require(p['policy']==policy and p['targets']==ids and p['seeds']==SEEDS and p['split']==split
            and all(p[k]==q[k] for k in ('binary','baseline','targets','seeds','split'))
            and p['binary']==sha(current/'bench')==sha(earlier/'bench')
            and p['baseline']==sha(root/f'ce-l2-{split}-1/seal.json'),'unmatched inputs')
    def trials(folder,method):
        file = Path(str(folder)+'-replay')/'trials.csv'
        if folder==current:
            for name in ('trials.csv','summary.csv','probes.csv'):
                require(sha(folder/name)==sha(file.parent/name),'replay drift')
        with file.open() as f:
            rows = [{k:int(v) if k not in ('target','method','start_gap_A') else v for k,v in row.items()}
                    for row in csv.DictReader(f)]
        require([(r['target'],r['seed'],r['method']) for r in rows]==
                [(t,s,m) for t in ids for s in SEEDS for m in ('continue',method)],'trial roster drift')
        return rows[::2],rows[1::2]
    first,a = trials(current,policy)
    prior,b = trials(earlier,control)
    require(first==prior,'shared control mismatch')
    result = contrast(a,b,SEEDS,split,BASE[-1],policy,BASE[-1],control)
    with (current/'probes.csv').open() as f:
        probes = list(csv.DictReader(f))
    require([r['target'] for r in probes]==ids,'probe roster drift')
    result.update({k:sum(int(r[k]) for r in probes) for k in ('probes','contacts','changed')})
    for key in ('frames','initial_failed','incomplete_starts'):
        result[key] = sum(x[key] for x in a)
    for key in ('evals','post','failed','errors','empty','top1','top3','top9','pool','frames','initial_failed'):
        result['control_'+key] = sum(x[key] for x in b)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    rows = [compare(args.root,s,p,c) for s in ('dev','held_out') for p,c in
            (('pocket','spread'),('novel','migrate'),('contact','migrate'))]
    require(not args.out.exists(),'choose a new report')
    save(args.out,rows)
