"""Cold-process, distinct ligand qualification using the existing P9 runner and Speed55 reader."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import struct
import subprocess
import threading
import time

from recovery_wave import CUDA_FLAGS as FLAGS, assign_receptors, by_task
from run_throughput_bench import REPO, Runner, require
from speed55 import sha, signature
from verify_scale import check_batch_mapping



# Opt-in one-axis override: name -> (screen flag, manifest key, manifest units per flag unit).
OVERRIDES = {
    'device_budget_mib': ('--device-budget-mib', 'device_budget_bytes', 1024 * 1024),
    'max_inflight': ('--max-inflight', 'max_inflight', 1),
    'streams': ('--resident-streams', 'resident_stream_limit', 1),
    'verify_overlap': ('--verify-overlap', 'verify_overlap', 1),
}
SWITCHES = {'reuse_workspaces': '--reuse-workspaces', 'dynamic_slots': '--dynamic-slots',
            'staged_opt00_workspace': '--staged-opt00-workspace'}
# verify_overlap has no fixed list: its range depends on max-inflight.
OVERRIDE_CHOICES = {'device_budget_mib': (4096, 8192, 16384), 'max_inflight': (4, 8, 16, 32),
                    'streams': (16, 32, 64, 128)}


def journal_check(path, ids):
    pending = {}
    finished = set()
    peak = 0
    finalized = False
    # Match journal.rs::frame byte-for-byte, including the final LF. Re-encoding
    # parsed JSON could mask altered whitespace, escapes or a torn last record.
    previous = '0' * 64
    with path.open('rb') as stream:
        for seq,line in enumerate(stream):
            prefix, marker, suffix = line.partition(b',"event":')
            require(marker and suffix.endswith(b'}\n'), f'incomplete journal frame {seq}')
            raw = suffix[:-2]
            digest = hashlib.sha256(f'{previous}:{seq}:'.encode() + raw).hexdigest()
            expected = f'{{"previous_sha256":"{previous}","sequence":{seq},"sha256":"{digest}"'
            require(prefix == expected.encode(), f'journal digest or sequence mismatch at {seq}')
            previous = digest
            event = json.loads(raw)
            kind = event['kind']
            if seq==0:
                require(kind=='header','missing header')
                continue
            require(not finalized,'events after finalization')
            if kind=='finalized':
                require(not pending and finished==ids and event['failed']==0,'invalid finalization')
                artifacts = event['artifacts']
                require(sorted(a['name'] for a in artifacts) == ['batch_manifest.json', 'batch_summary.tsv'],
                        'unexpected finalized batch artifacts')
                for artifact in artifacts:
                    require(sha(path.parent/artifact['name']) == artifact['sha256'], 'batch artifact drift')
                require(sha(path.parent/'results.parquet') == event['dataset_sha256'], 'published DB drift')
                finalized = True
                continue
            key = event['task_id']
            require(key in ids and key not in finished and event['attempt']==1,'unexpected task or attempt')
            expect = {None:'intent','intent':'observed','observed':'db_commit'}[pending.get(key)]
            require(kind==expect,'invalid task transition')
            if kind=='db_commit':
                del pending[key]
                finished.add(key)
            else:
                pending[key] = kind
            peak = max(peak,len(pending))
            require(peak<=32,'credit cap exceeded')
    require(finalized and not pending and finished==ids,'incomplete journal')
    return peak


def summarize(m, tasks, *, expected_stored_modes=3):
    require(type(expected_stored_modes) is int and expected_stored_modes in (3, 9),
            'invalid expected_stored_modes')
    keys = [t['task_id'] for t in tasks]
    require(len(keys)==len(set(keys))==len({t['ligand_row'] for t in tasks}),'duplicate ligand task')
    a,cfg = m['accounting'],m['configuration']
    require(a['pipeline_drained'] and a['credits_released'] and a['tasks_total']==a['completed']==len(tasks)
            and not a['failed'] and not a['cancelled'] and not m['verified_tasks_reused'],'incomplete or reused')
    require(cfg['backend']=='cuda' and cfg['ptx_source']=='rust-bundled' and cfg['ordered_pair_gradients'] and
            cfg['resident_mc'] and type(cfg['store_modes']) is int and cfg['store_modes']==expected_stored_modes,
            'invalid execution')
    require([r['task_id'] for r in m['tasks']]==keys,'task loss or order drift')
    require(m['recovery_profile']['verify_inputs']['count'] == 2 * len(keys), 'verification count drift')
    for r,t in zip(m['tasks'],tasks,strict=True):
        require(r['receptor']==t['receptor'] and r['ligand'].endswith(f"#row={t['ligand_row']}"), 'input drift')
        require(r['seed']==t['seed'] and r['status']=='completed' and r['evaluations_complete'] and
                r['device_ordinal']==0 and r['total_evaluations']>0 and
                type(r['modes_written']) is int and r['modes_written']==expected_stored_modes,
                'invalid task result')
    groups = {}
    for r in m['tasks']:
        require(type(r['ligand_atoms']) is int and r['ligand_atoms'] > 0 and
                type(r['torsions']) is int and r['torsions'] >= 0, 'missing atom or torsion count')
        for label in ('all','small' if r['ligand_atoms']<=24 else 'large',
                      'low_torsion' if r['torsions']<=5 else 'high_torsion'):
            groups.setdefault(label,[]).append(r['total_ms'])
    return {k:dict(n=len(v),p50_task_ms=statistics.median(v),
                   p95_task_ms=sorted(v)[math.ceil(.95*len(v))-1] if len(v)>=100 else None) for k,v in groups.items()}


def verify_readback(lines, manifest):
    tasks = manifest['tasks']
    parsed = by_task(('\n'.join(lines)+'\n').encode(), [r['task_id'] for r in tasks])
    for r in tasks:
        bits, modes, calls, *hashes, effort = parsed[r['task_id']].split('\t')
        require(re.fullmatch('[0-9a-f]{16}', bits) and
                all(re.fullmatch('[0-9a-f]{64}', s) for s in hashes), 'result digest shape')
        score, = struct.unpack('>d', bytes.fromhex(bits))
        # The summary is rounded to six decimals, the DB retains the FP64 score.
        require(math.isfinite(score) and abs(score - r['best_reported_score']) <= 5.001e-7,
                'nonfinite or inconsistent rank one score')
        metrics = json.loads(effort)
        require(int(calls)==r['total_evaluations']==metrics['total_evaluations'] and
                int(modes)==r['modes_written']==metrics['num_modes_written'] and
                metrics['num_modes_requested']==9 and metrics['chains_requested']==1024,
                'wrong stored effort or modes')


def check_cli_limits(flags):
    """Mirror the `screen` parser's cross-flag limits, so a bad override fails before launch."""
    value = lambda flag: int(flags[flags.index(flag)+1]) if flag in flags else None
    inflight, streams, overlap = map(value, ('--max-inflight', '--resident-streams', '--verify-overlap'))
    require(streams is None or streams <= inflight, f'--resident-streams {streams} exceeds --max-inflight {inflight}')
    require(overlap is None or (0 < overlap < inflight <= 32),
            f'--verify-overlap {overlap} must be positive and below --max-inflight {inflight}, at most 32')


def apply_override(flags, override):
    """Replace exactly one execution setting; never adjust a second one to make it fit."""
    require(len(override) == 1, 'exactly one override axis is allowed')
    (name, value), = override.items()
    if name in SWITCHES:
        require(value is True and SWITCHES[name] not in flags, 'invalid boolean override')
        return [*flags, SWITCHES[name]]
    require(name in OVERRIDES and type(value) is int and
            (name not in OVERRIDE_CHOICES or value in OVERRIDE_CHOICES[name]), 'unsupported override')
    flag = OVERRIDES[name][0]
    flags = list(flags)
    if flag in flags:
        flags[flags.index(flag)+1] = str(value)
    else:
        # Only verification overlap can be absent from a base command.
        flags.extend([flag, str(value)])
    check_cli_limits(flags)
    return flags


def check_switches(batch, flags):
    # Unlike the always-recorded switches, the staged trial is absent when off.
    check_batch_mapping(batch, SWITCHES['staged_opt00_workspace'] in flags)
    for name, flag in SWITCHES.items():
        if name != 'staged_opt00_workspace':
            require(batch['configuration'].get(name) is (flag in flags), f'wrong switch: {name}')


def check_override_receipt(configuration, override):
    (name, value), = override.items()
    if name in SWITCHES:
        require(value is True and configuration.get(name) is True, f'missing switch: {name}')
        if name == 'staged_opt00_workspace':
            require(configuration.get('ordered_pair_gradients') is True and
                    configuration.get('cuda_mapping') == 'ordered-pair-staged-opt00-warp4-per-chain',
                    'wrong staged OPT00 workspace mapping')
        return
    _, key, scale = OVERRIDES[name]
    require(type(configuration.get(key)) is int and configuration[key] == value * scale, f'override not recorded in manifest: {key}')


def execution_flags(multi, inline_verify, multi_overlap=False, override=None, width_series=False):
    flags = list(FLAGS)
    if multi_overlap:
        require(multi and not inline_verify, 'multi-overlap requires multi without inline verification')
        flags.extend(['--verify-overlap-receptors', '4'])
    elif multi or inline_verify:
        # Keep the original multi-receptor control synchronous.
        offset = flags.index('--verify-overlap')
        del flags[offset:offset+2]
    if width_series:
        # A distinct control cohort: the explicit 32-stream setting is illegal
        # at smaller widths. Use default streams and the same overlap at every
        # width, including the 32-task control. Never compare to stock as one axis.
        require(override and set(override)=={'max_inflight'} and multi_overlap,
                'width series requires --multi --multi-overlap and --max-inflight')
        offset = flags.index('--resident-streams')
        del flags[offset:offset+2]
        flags[flags.index('--verify-overlap')+1] = '2'
    if override:
        if 'verify_overlap' in override:
            require(not inline_verify, 'verify-overlap override conflicts with inline verification')
            require(multi_overlap or not multi, 'multi verify-overlap override requires --multi-overlap')
        flags = apply_override(flags, override)
    return flags


def soak_steps(hours):
    require(type(hours) is int and hours in (1, 6), 'unsupported soak duration')
    # Fixed before launch; never retune the workload to reach a time threshold.
    return {1: 24, 6: 160}[hours]


def main(fd,local,reader,out,*sizes,multi=False,inline_verify=False,multi_overlap=False,soak_hours=None,override=None,width_series=False):
    if not __debug__:
        raise RuntimeError('assertions required')
    require(len(set(sizes)) == len(sizes) and all(0 < n <= 100000 for n in sizes), 'invalid scale sizes')
    require(not multi or min(sizes) >= 4, 'multi requires at least four tasks')
    require(not override or soak_hours is None, 'soak is a fixed workload; no overrides')
    flags = execution_flags(multi, inline_verify, multi_overlap, override, width_series)
    out.mkdir()
    if soak_hours is not None:
        require(multi_overlap and sizes == (100000,), 'soak needs one 100k mixed overlap run')
        steps = soak_steps(soak_hours)
    runner = Runner(out,timeout_s=43200 if soak_hours else 14400)
    library = local/'speed22'
    pack = library/'pack'
    require(sha(pack/'prepared-library.pack')=='1bf5dc03f14f8482b6e670905c3bea236cdb0e387a106db1825e6ee39a6841e5','library drift')
    require(sha(library/'screen.json')==json.loads((library/'run-1797812175159366343.json').read_text())['manifest'],'manifest drift')
    source = json.loads((library/'screen.json').read_text())
    with (library/'ledger.csv').open() as f:
        molecules = {v['id']:v['connectivity'] for v in csv.DictReader(f) if v['atoms']}
    if soak_hours:
        flags[flags.index('--mc-steps')+1] = str(steps)
        flags.append('--progress')
    if multi:
        assign_receptors(source['tasks'])
    binary,read_sha = sha(fd),sha(reader)
    write = lambda v:json.dumps(v,allow_nan=False)+'\n'
    (out/'plan.json').write_text(write(dict(binary=binary,script=sha(Path(__file__)),reader=read_sha,
        library=sha(pack/'prepared-library.manifest'),source=sha(library/'screen.json'),flags=flags,sizes=sizes,
        multi=multi,receptor_stride=1 if multi else None, soak_hours=soak_hours,
        **({'override': override, 'width_series': width_series} if override else {}),
        inputs={p:sha(Path(p)) for p in sorted({t[k] for t in source['tasks'][:max(32,*sizes)]
                                               for k in ('receptor','box_json')})})))
    for name,n in [('warm',32),*[(str(s),s) for s in sizes]]:
        tasks = source['tasks'][:n]
        receptor_count = len({t['receptor'] for t in tasks})
        require(receptor_count == (4 if multi else 1), 'wrong receptor count')
        ids = {t['task_id'] for t in tasks}
        require(len({molecules[t] for t in ids})==len(ids)==n and n>0,'not distinct input molecules')
        require(sha(fd)==binary and sha(reader)==read_sha,'binary drift')
        manifest = out/(name+'.json')
        manifest.write_text(write(dict(source,tasks=tasks)))
        dest = out/name
        cmd = [str(fd),'screen','--manifest',str(manifest),'--ligand-library',str(pack),'--out-dir',str(dest),*flags]
        start = time.monotonic()
        done = threading.Event()
        first = []
        def observe():
            journal = dest/'journal.jsonl'
            marker = b'"kind":"db_commit"'
            offset = 0
            while not done.wait(.01):
                if journal.exists():
                    with journal.open('rb') as f:
                        f.seek(max(0, offset - len(marker) + 1))
                        if marker in f.read(1048576):
                            first.append(time.monotonic()-start)
                            return
                        offset = f.tell()
        monitor = threading.Thread(target=observe)
        monitor.start()
        with (out/(name+'.gpu.csv')).open('x') as log:
            watch = subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,utilization.gpu,memory.used','--format=csv,nounits','-lms','500'],stdout=log)
            try:
                record = runner.attempt(name,cmd,vram=True,trace_memory=bool(soak_hours))
            finally:
                done.set()
                monitor.join()
                watch.terminate()
                watch.wait()
        m = json.loads((dest/'batch_manifest.json').read_text())
        groups = summarize(m,tasks)
        check_switches(m, flags)
        if override:
            check_override_receipt(m['configuration'], override)
        if multi_overlap:
            expected_overlap = int(flags[flags.index('--verify-overlap')+1])
            if width_series:
                require(m['configuration'].get('resident_stream_limit') == 16, 'default stream limit changed')
            require(m['configuration'].get('verify_overlap') == expected_overlap and
                    m['configuration'].get('verify_overlap_receptors') == 4,
                    'missing multi-receptor overlap receipt')
        require(sha(dest/'results.parquet')==m['result_db_sha256'],'DB hash mismatch')
        peak = journal_check(dest/'journal.jsonl',ids)
        actual = subprocess.check_output([reader,str(n)],cwd=dest,text=True).splitlines()
        verify_readback(actual,m)
        if not multi:
            with (local/'speed33/current.tsv').open() as f:
                require(signature(f,ids)==signature(actual,ids),'stored pose or effort regression')
        header = json.loads(next(iter((dest/'journal.jsonl').open())))['event']
        require(header['kernel_sha256']==sha(REPO/'kernels/rust-ptx/fd_cuda_kernels.ptx'), 'unexpected PTX')
        row = dict(name=name,count=n,unique=n,manifest_sha256=sha(manifest),result_sha256=m['result_db_sha256'],
                   throughput=n*1000/record['wall_ms'],wall_ms=record['wall_ms'],first_visible_journal_commit_s=first[0] if first else None,
                   first_commit_missing_reason=None if first else 'not observed before process exit',
                   receptor_count=receptor_count, monitored_wall=True,
                   peak_open=peak,cache=m['grid_cache'],stages=m['stage_timing_ms'],groups=groups,
                   batches=m['batches'], kernel=header['kernel_sha256'], reference_checked=not multi,
                   peak_rss_mib=record['peak_rss_mib'],peak_process_vram_mib=record['peak_process_vram_mib'])
        with (out/'verified.jsonl').open('a') as f:
            f.write(write(row))
        print(name,row['throughput'],peak,record['peak_process_vram_mib'],flush=True)
        if soak_hours and name != 'warm':
            require(record['wall_ms'] >= soak_hours*3600000, 'soak duration not reached')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('fd','local','reader','out'):
        p.add_argument(field, type=Path)
    p.add_argument('sizes',nargs='+',type=int)
    p.add_argument('--multi',action='store_true')
    p.add_argument('--inline-verify',action='store_true',
                   help='verify synchronously as in the multi-receptor control; keep both input checks')
    p.add_argument('--multi-overlap', action='store_true',
                   help='opt in to bounded overlap across four receptor paths (requires --multi)')
    p.add_argument('--soak-hours', type=int, choices=(1, 6), help='fixed deeper 100k workload; not a speed comparison')
    p.add_argument('--width-series', action='store_true',
                   help='separate inflight sweep control: default streams, overlap 2, four receptors')
    axis = p.add_mutually_exclusive_group()
    for name, flag in SWITCHES.items():
        axis.add_argument(flag, dest=name, action='store_true', default=None)
    for name, (flag, _, _) in OVERRIDES.items():
        option = '--streams' if name == 'streams' else flag
        axis.add_argument(option, dest=name, type=int, choices=OVERRIDE_CHOICES.get(name),
                          help=f'opt-in single-axis override of screen {flag}')
    args = p.parse_args()
    override = {name: getattr(args, name) for name in (*OVERRIDES, *SWITCHES) if getattr(args, name) is not None}
    main(*(v.resolve() for v in (args.fd,args.local,args.reader,args.out)), *args.sizes,
         multi=args.multi, inline_verify=args.inline_verify, multi_overlap=args.multi_overlap,
         soak_hours=args.soak_hours, override=override or None, width_series=args.width_series)
