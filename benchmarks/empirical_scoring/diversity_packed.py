"""CH60: paired four-receptor packed diverse2 screening with/without verification overlap."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from time import monotonic
import diversity_batch as batch
from conf33 import read,sha
from ensemble64 import require,tasks


def inputs(root,binary):
    plan = batch.plans(root,binary)['B']
    ids = sorted(plan['prepared'])[:4]
    plan.update(prepared={t:plan['prepared'][t] for t in ids},seeds=[42,43])
    rows = {}
    manifest = []
    for item in tasks(plan):
        path = item.pop('ligand')
        item['ligand_row'] = rows.setdefault(path,len(rows))
        manifest.append(item)
    require(len(rows)==8 and len(manifest)==64,'unexpected packed cohort')
    return plan,list(rows),manifest


def build(binary,rows,out):
    for j,name in enumerate(rows):
        dst = out/str(j)
        dst.mkdir()
        for suffix in ('.fdmol','.pdbqt'):
            src = Path(name).with_suffix(suffix)
            shutil.copyfile(src,dst/src.name)
            require(sha(src)==sha(dst/src.name),'staging drift')
    path = out/'paths.txt'
    path.write_text(''.join(f'{j}/{Path(name).name}\n' for j,name in enumerate(rows)))
    with (out/'pack.log').open('x') as log:
        for args in [['build','--fdmol-list',path,'--out',out/'library'],['verify',out/'library']]:
            subprocess.run([binary,'prepared-library',*args],stdout=log,stderr=log,check=True,timeout=120)


def flags(plan,library,arm):
    require(arm in ('A','B'),'unknown treatment')
    return [*plan['flags'],'--resume','--ligand-library',str(library),'--resident-streams','32',
            *(['--verify-overlap','16','--verify-overlap-receptors','4'] if arm=='B' else [])]


def run(root,binary,out,smoke):
    plan,rows,manifest = inputs(root,binary)
    out.mkdir(mode=0o700)
    build(binary,rows,out)
    order = 'AB' if smoke else batch.timing.ORDER
    meta = dict(plan=plan,order=order,source=sha(Path(__file__)),rows=rows,
                revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                library={p.name:sha(p) for p in (out/'library').iterdir()})
    (out/'run.json').write_text(json.dumps(meta))
    with (out/'attempts.jsonl').open('x') as log:
        for i,arm in enumerate(order):
            d = out/f'{i:02}-{arm}'
            d.mkdir()
            (d/'plan.json').write_text(json.dumps(plan))
            for name,items in [('warm',manifest[:5]),('all',manifest)]:
                inp = d/(name+'.json')
                inp.write_text(json.dumps(dict(tasks=items)))
                cmd = [str(binary),*flags(plan,out/'library',arm),'--manifest',str(inp),'--out-dir',str(d/name)]
                receipt = dict(index=i,arm=arm,name=name,command=cmd,meta=sha(out/'run.json'))
                try:
                    with (d/(name+'.log')).open('x') as stream:
                        start = monotonic()
                        proc = subprocess.run(cmd,stdout=stream,stderr=stream,timeout=300)
                        elapsed = monotonic()-start
                    receipt.update(exit=proc.returncode,wall=elapsed)
                    proc.check_returncode()
                    m = read(d/name/'batch_manifest.json')
                    require(m['accounting']['completed']==len(items) and m['configuration']['ordered_pair_gradients'],'batch failed')
                    hashes = {r['task_id']:[sha(d/name/'tasks'/r['task_id']/f) for f in ('manifest.json','empirical_pool.json')] for r in items}
                    seal = d/(name+'.seal.json')
                    seal.write_text(json.dumps(dict(hashes=hashes,wall=elapsed,plan=sha(d/'plan.json'))))
                    receipt.update(seal=sha(seal),batch=sha(d/name/'batch_manifest.json'))
                except Exception as exc:
                    receipt.update(reason=str(exc))
                    raise
                finally:
                    print(json.dumps(receipt),file=log,flush=True)
    require(sha(binary)==plan['binary'],'executable changed')
    print(sha(out/'attempts.jsonl'))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','binary','out'):
        p.add_argument(key,type=lambda s:Path(s).resolve())
    p.add_argument('--smoke',action='store_true')
    run(**vars(p.parse_args()))
