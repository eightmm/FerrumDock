"""CH61 paired scaling gate: 8 dev targets x 5 seeds x 8 streams; one pre-existing plan per width."""
import argparse
import csv
import json
from pathlib import Path
import diversity_screen as screen
from diversity_audit import paired_cost
from diversity_timing import ORDER
from conf33 import read,sha,save,launch
from ensemble64 import require,tasks,SEEDS


def run(root,binary,out):
    out.mkdir(mode=0o700)
    plans = screen.batch.plans(root,binary)
    for plan in plans.values():
        plan['seeds'] = SEEDS
    with (out/'attempts.jsonl').open('x') as log:
        for i,label in enumerate(ORDER):
            directory = out/f'{i:02}-{label}'
            directory.mkdir()
            plan = plans[label]
            (directory/'plan.json').write_text(json.dumps(plan))
            row = dict(index=i,label=label,source=sha(Path(__file__)))
            try:
                launch(binary,directory,plan,list(tasks(plan)))
                row.update(seal=sha(directory/'all.seal.json'),batch=sha(directory/'all/batch_manifest.json'),
                           warm=sha(directory/'warm.seal.json'),status='complete')
            except Exception as exc:
                row.update(status='failed',reason=str(exc))
                raise
            finally:
                print(json.dumps(row),file=log,flush=True)
    print(sha(out/'attempts.jsonl'))


def report(local,root,binary,out,raw,digest):
    log = raw/'attempts.jsonl'
    require(sha(log)==digest,'attempts drift')
    records = [json.loads(line) for line in log.read_text().splitlines()]
    require(len(records)==len(ORDER),'incomplete attempts')
    out.mkdir()
    rows = []
    for i,(label,r) in enumerate(zip(ORDER,records,strict=True)):
        directory = raw/f'{i:02}-{label}'
        require(r==dict(index=i,label=label,source=sha(Path(__file__)),seal=sha(directory/'all.seal.json'),
                        batch=sha(directory/'all/batch_manifest.json'),warm=sha(directory/'warm.seal.json'),status='complete'),
                'invalid attempt')
        result = out/directory.name
        width = 5 if label=='A' else 32
        screen.run(local,root,binary,result,width,directory,r['seal'],None)
        with (result/'summary.csv').open() as f:
            stats, = csv.DictReader(f)
        if not i:
            reference = stats
            control = directory
        require(all(stats[k]==reference[k] for k in ('ptx','binary','calls','ranked_sha','trials','stream_tasks','output_modes')),
                'summary drift')
        require(sha(result/'trials.csv')==sha(out/'00-A/trials.csv'),'trial drift')
        for task in read(directory/'all.json')['tasks']:
            k = task['task_id']
            require(screen.signature(directory/'all/tasks'/k)==screen.signature(control/'all/tasks'/k),
                    f'run {i}: scientific drift for {k}')
        stats['compared'] = True
        rows.append(dict(index=i,**stats))
    save(out/'runs.csv',rows)
    stats = paired_cost([float(r['wall']) for r in rows],ORDER)
    for width in (5,32):
        subset = [r for r in rows if int(r['width'])==width]
        wall = sum(float(r['wall']) for r in subset)
        count = sum(int(r['trials']) for r in subset)
        stats[f'width{width}_s'] = wall
        stats[f'width{width}_trials_per_s'] = count/wall
    save(out/'summary.csv',[stats])
    print(stats)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('local','root','binary','out'):
        p.add_argument(key,type=lambda x:Path(x).resolve())
    p.add_argument('--raw',type=Path)
    p.add_argument('--digest')
    args = p.parse_args()
    if bool(args.raw)!=bool(args.digest):
        p.error('replay requires both raw and digest')
    if args.raw:
        report(**vars(args))
    else:
        run(args.root,args.binary,args.out)
