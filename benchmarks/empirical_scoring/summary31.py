"""Summarize fixed CPU checkpoint/replica controls without conflating reference metrics."""
import csv
import json
import sys
from pathlib import Path


def main(root, output):
    if not __debug__:
        raise RuntimeError('assertions required')
    rows = []
    for name, expected in [('mc',200),('mc_checkpoint_continue',160)]:
        with (root/(name+'.jsonl')).open() as f:
            data = list(map(json.loads,f))
        assert data[-1]==dict(record='completion',completed=True)
        trials = [r for r in data if r['record']=='run']
        assert len(trials)==expected and len({v['run_id'] for v in trials})==expected
        cohorts = {}
        for v in trials:
            key = v['complex'], v['seed']
            assert v['initial_starts_match'] and v['cohort_sha256']==cohorts.setdefault(key,v['cohort_sha256'])
            assert v['status']=='ok' and v['controller_matches_measured'] and not v['unknown_evaluation_work']
            assert 0 < v['measured_joint_evaluations'] <= v['evaluation_cap']
        for arm in sorted({v['strategy'] for v in trials}):
            for cap in (8192,32768):
                sub = [v for v in trials if v['strategy']==arm and v['evaluation_cap']==cap]
                assert len(sub)==20 and {(v['complex'],v['seed']) for v in sub}=={
                    (t,k) for t in ('3ptb','1stp','1hsg','10gs') for k in range(42,47)}
                rows.append(dict(arm=arm,cap=cap,trials=len(sub),eval=sum(v['measured_joint_evaluations'] for v in sub),
                                 energy_only=sum(v['measured_energy_only_evaluations'] for v in sub),
                                 common_top1=sum(v['common_output']['top1_success_2a'] for v in sub),
                                 common_top9=sum(v['common_output']['topk_success_2a'] for v in sub)))
    with output.open('x',newline='') as stream:
        w = csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
