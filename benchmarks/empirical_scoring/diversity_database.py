"""CH63: compare durable individual files with the text+pool Result DB, same packed diverse2 tasks."""
import argparse
import json
from pathlib import Path
import subprocess
import time
import diversity_packed as packed
import diversity_shared as shared
from diversity_timing import ORDER
from ensemble64 import require,tasks
from conf33 import read,sha


def prepare(root,binary):
    plan = shared.cohort(root,binary,16)['B']
    rows,items = {},[]
    for item in tasks(plan):
        path = item.pop('ligand')
        item['ligand_row'] = rows.setdefault(path,len(rows))
        items.append(item)
    require(len(rows)==32 and len(items)==128,'unexpected input count')
    return plan,list(rows),items


def command(binary,plan,out,manifest,dest,arm):
    flags = packed.flags(plan,out/'library','B')
    # Only one receptor. Keep overlap, omit the multi-path permission.
    require(flags[-2:]==['--verify-overlap-receptors','4'],'overlap policy changed')
    return [str(binary),*flags[:-2],*(['--result-db'] if arm=='B' else []),
            '--manifest',str(manifest),'--out-dir',str(dest)]


def run(root,binary,out,smoke):
    plan,rows,items = prepare(root,binary)
    out.mkdir(mode=0o700)
    packed.build(binary,rows,out)
    order = 'AB' if smoke else ORDER
    meta = dict(plan=plan,rows=rows,order=order,source=sha(Path(__file__)),
                revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                library={p.name:sha(p) for p in (out/'library').iterdir()})
    (out/'run.json').write_text(json.dumps(meta))
    for group,part in [('warm',items[:5]),('all',items)]:
        (out/(group+'.json')).write_text(json.dumps(dict(tasks=part)))
    with (out/'attempts.jsonl').open('x') as log:
        for i,label in enumerate(order):
            folder = out/f'{i:02}-{label}'
            folder.mkdir()
            for name in ('warm','all'):
                cmd = command(binary,plan,out,out/(name+'.json'),folder/name,label)
                row = dict(index=i,label=label,name=name,cmd=cmd,meta=sha(out/'run.json'))
                try:
                    with (folder/(name+'.log')).open('x') as stream:
                        start = time.monotonic()
                        p = subprocess.run(cmd,stdout=stream,stderr=stream,timeout=300)
                        row.update(exit=p.returncode,wall=time.monotonic()-start)
                    p.check_returncode()
                    manifest = folder/name/'batch_manifest.json'
                    row.update(batch=sha(manifest),journal=sha(folder/name/'journal.jsonl'))
                    m = read(manifest)
                    require(m['accounting']['completed']==(5 if name=='warm' else len(items)),'incomplete batch')
                    if label=='B':
                        require(m['result_db_format']=='text-empirical-pool-v1' and
                                m['result_db_sha256']==sha(folder/name/'results.parquet'),'database drift')
                    else:
                        row['files'] = {p.relative_to(folder/name).as_posix():sha(p) for p in (folder/name/'tasks').glob('*/*')}
                except Exception as exc:
                    row.update(reason=str(exc))
                    raise
                finally:
                    print(json.dumps(row),file=log,flush=True)
    require(sha(binary)==plan['binary'],'executable drift')
    print(sha(out/'attempts.jsonl'))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','binary','out'):
        p.add_argument(key,type=lambda s:Path(s).resolve())
    p.add_argument('--smoke',action='store_true')
    run(**vars(p.parse_args()))
