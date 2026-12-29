"""CH62: fixed-receptor throughput with distinct prepared ligands. No native-pose labels."""
import argparse
import json
from pathlib import Path
import subprocess
from diversity_batch import plans
from diversity_timing import SOURCE,ORDER
from ensemble64 import tasks,require
from conf33 import launch,read,sha


def cohort(root,binary,n):
    source = root/'expand1/gpu2/plan.json'
    require(sha(source)==SOURCE,'source drift')
    data = read(source)['prepared']
    receptor = data['10gs']
    prepared,seen = {},set()
    for t,v in sorted(data.items()):
        picks = v['arms']['diverse2']
        if len(set(picks))!=2 or v['smiles'] in seen:
            continue
        seen.add(v['smiles'])
        for c in set(picks):
            conf = v['selected'][c]
            p = Path(conf['path'])
            require(sha(p)==conf['receipt']['fdmol_sha256'] and sha(p.with_suffix('.pdbqt'))==conf['receipt']['pdbqt_sha256'],
                    'prepared input drift')
        prepared[t] = dict(v,arms={'diverse2':picks},**{k:receptor[k] for k in ('receptor','receptor_sha','box','box_sha')})
        if len(prepared)==n:
            break
    require(len(prepared)==n,'incomplete ligand cohort')
    return {label:dict(p,prepared=prepared,shared_receptor='10gs') for label,p in plans(root,binary).items()}


def run(root,binary,out,pilot):
    options = cohort(root,binary,64 if pilot else 16)
    out.mkdir(mode=0o700)
    order = 'AB' if pilot else ORDER
    meta = dict(revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                source=sha(Path(__file__)),binary=sha(binary),order=order)
    (out/'run.json').write_text(json.dumps(meta))
    with (out/'attempts.jsonl').open('x') as log:
        for i,label in enumerate(order):
            d = out/f'{i:02}-{label}'
            d.mkdir()
            plan = options[label]
            (d/'plan.json').write_text(json.dumps(plan))
            r = dict(index=i,label=label,run=sha(out/'run.json'))
            try:
                launch(binary,d,plan,list(tasks(plan)))
                r.update(seal=sha(d/'all.seal.json'),batch=sha(d/'all/batch_manifest.json'),
                         warm=sha(d/'warm.seal.json'),status='complete')
            except Exception as exc:
                r.update(status='failed',reason=str(exc))
                raise
            finally:
                print(json.dumps(r),file=log,flush=True)
    print(sha(out/'attempts.jsonl'))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','binary','out'):
        p.add_argument(key,type=lambda s:Path(s).resolve())
    p.add_argument('--pilot',action='store_true',help='one pair at 64 instead of ten pairs at 16')
    run(**vars(p.parse_args()))
