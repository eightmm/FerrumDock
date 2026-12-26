"""Cross-check sealed Q34/Q36 PB2 winners against their exact native SDF rank."""
import sys
from pathlib import Path

from streams36 import hashes, inputs, native, read, require, sha
from screen32 import load,save


def main(archive,first,second,dest):
    plan = read(archive/'plan.json')
    seal = read(archive/'all.seal.json')
    require(sha(archive/'plan.json')==seal['plan'], 'plan drift')
    tasks = {r['task_id']:r for r in read(archive/'all.json')['tasks']}
    require(tasks.keys()==seal['hashes'].keys() and len(tasks)==6710,'archive roster')
    states,rows = {},{}
    for run,count in [(first,8640),(second,900)]:
        records = load(run/'joint.csv')
        require(len(records)==count,'incomplete PB2 results')
        for r in records:
            key,t = r['task'],r['target']
            cid,rank = int(r['candidate_id']),int(r['native_rank'])
            label = tuple(r[k] for k in ('top1','valid','joint','native_rank'))
            ident = (key,cid)
            if ident in rows:
                require(rows[ident]==label,'conflicting PB2 labels')
                continue
            meta = plan['prepared'][t]
            if t not in states:
                states[t] = inputs(t,meta,None)
            folder = archive/'all/tasks'/key
            require(hashes(folder)==seal['hashes'][key],key)
            m,pool = read(folder/'manifest.json'),read(folder/'empirical_pool.json')
            conf = meta['selected'][int(r['winner'])]
            require(tasks[key]['ligand']==conf['path'] and 1<=rank<=len(m['poses']) and
                    m['poses'][rank-1]['candidate_id']==cid,'native rank or input mismatch')
            native(folder,m,pool,tasks[key],states[t],conf['serials'],rank)
            rows[ident] = label
    save(dest,[dict(task=k,candidate_id=c,top1=h,valid=v,joint=j,native_rank=p)
               for (k,c),(h,v,j,p) in rows.items()])
    print(len(rows),'distinct PB2 winners verified;',sum(v[3]!='1' for v in rows.values()),'below local rank one')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
