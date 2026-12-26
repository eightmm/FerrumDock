"""Q25: contrast the first G1 hit with the decoy winner, then audit blind rules."""
import csv
from pathlib import Path
from collections import Counter
import sys
import numpy as np
from frozen24 import CORE, TERMS, EXCLUDED, require, read


def save(path,rows):
    with path.open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main(data,contacts,out):
    z=np.load(data);mask=~np.isin(z['targets'],list(EXCLUDED))
    ts=z['targets'][mask];seeds=z['seeds'][mask];x=z['x'][mask];n=len(x);row=np.arange(n)
    require(list(zip(ts,seeds))==[(t,i) for t in sorted(set(ts)) for i in range(42,47)] and n==1515,'rows')
    order=np.argsort(np.add.accumulate(x*CORE,axis=2)[:,:,-1],axis=1,kind='stable')
    x=x[row[:,None],order];ids=z['ids'][mask][row[:,None],order]
    g=np.add.accumulate(x*CORE,axis=2)[:,:,-1]
    features=[v for t in sorted(set(ts)) for v in read(contacts/(t+'.json'))]
    f={k:np.array([v[k] for v in features]).reshape(n,20) for k in features[0] if k!='diagnostic_missing'}
    rules={'base':0,'cross1':-f['cross'],'cross3':-3*f['cross'],'same3':-3*f['same'],'support':-f['support'],'polar':-.2*f['polar'],'buried':.2*f['buried'],'contacts':-.05*f['contacts']}
    models={'G1':g,'MS':g+1.125*x[:,:,17]+.0625*x[:,:,11]}
    pred={(name,rule):(score+delta)[:,:3].argmin(axis=1) for name,score in models.items() for rule,delta in rules.items()}
    rms=z['rmsd'][mask][row[:,None],order];h=rms<=2
    first=np.where(h.any(axis=1),h.argmax(axis=1)+1,0);miss=first>1
    require([(first==0).sum(),(first==1).sum(),miss.sum()]==[192,851,472],'baseline')
    out.mkdir();idx=np.random.default_rng(20261226).integers(303,size=(10000,303));stats=[];choices=[]
    for (name,rule),p in pred.items():
        b=pred[name,'base'];y=h[row,p];v=h[row,b];d=(y.astype(int)-v).reshape(-1,5).mean(axis=1)*100
        lo,hi=np.quantile(d[idx].mean(axis=1),[.025,.975]);stats.append(dict(base=name,rule=rule,hits=y.sum(),changes=(b!=p).sum(),gain=(y&~v).sum(),loss=(v&~y).sum(),delta=d.mean(),lo=lo,hi=hi))
        choices.extend(dict(target=t,seed=s,base=name,rule=rule,selected_g1_rank=k+1,id=ids[i,k],rmsd=rms[i,k]) for i,(t,s,k) in enumerate(zip(ts,seeds,p)))
    save(out/'rules.csv',stats);save(out/'choices.csv',choices)
    for r in stats:print(*list(r.values())[:6])
    vals=dict(g1_gap=g,**{name:x[:,:,k] for k,name in enumerate(TERMS)},**f)
    pairs=[];summary=[];j=first-1
    for i in row[miss]:
        a=features[i*20];b=features[i*20+j[i]]
        pairs.append(dict(target=ts[i],seed=seeds[i],hit_rank=first[i],decoy_rmsd=rms[i,0],hit_rmsd=rms[i,j[i]],decoy_id=ids[i,0],hit_id=ids[i,j[i]],recovered_contacts=';'.join(sorted(set(a['diagnostic_missing'])-set(b['diagnostic_missing']))),**{k:v[i,j[i]]-v[i,0] for k,v in vals.items()}))
    save(out/'pairs.csv',pairs)
    for k,v in vals.items():
        a=v[miss,0];b=v[row[miss],j[miss]];d=b-a
        summary.append(dict(feature=k,decoy_mean=a.mean(),hit_mean=b.mean(),delta_mean=d.mean(),delta_median=np.median(d),greater=(d>1e-8).sum(),less=(d< -1e-8).sum(),tied=(abs(d)<=1e-8).sum()))
        if k in ('g1_gap','vina_inter','vina_intra','diagnostic_jaccard','polar','contacts','buried','support','cross','metal','hbond','torsion_strain'):print(k,*[round(v,3) for v in list(summary[-1].values())[1:]])
    save(out/'contrast.csv',summary)
    print('targets',len(set(ts[miss])),'gap',np.quantile([p['g1_gap'] for p in pairs],[.25,.5,.75]),'gap<=1',sum(p['g1_gap']<=1 for p in pairs))
    print(Counter(c.split(':')[0] for p in pairs for c in set(z.split(':')[0] for z in p['recovered_contacts'].split(';') if z)))
    save(out/'coverage.csv',[dict(target=t,seed=s,first_hit=k,rank1_rmsd=rms[i,0],closest_rmsd=rms[i].min()) for i,(t,s,k) in enumerate(zip(ts,seeds,first))])


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
