import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
try:
    import numpy as np
    import diversity_batch as batch
    import diversity_batch_report as report
    import diversity_packed as packed
    import diversity_screen as screen
except ModuleNotFoundError as exc:
    if exc.name not in {'numpy','scipy','rdkit'}:
        raise
    report = None


@unittest.skipIf(report is None,'requires numerical benchmark environment')
class DiversityBatchTests(unittest.TestCase):
    def test_width_only_and_packed_row_seed_identity(self):
        flags = ['screen','--max-inflight','5','--mc-steps','30']
        base = dict(flags=flags,prepared={str(i):dict(
            receptor=f'r{i}',box=f'b{i}',arms={'diverse2':[0,1]*4},
            selected=[{'path':f'{i}/{c}'} for c in (0,1)]) for i in range(8)})
        with patch.object(batch.timing,'prepare',return_value={'B':base}):
            options = batch.plans(None,None)
            self.assertEqual(options['A']['flags'],flags)
            self.assertEqual(options['B'],dict(base,flags=['screen','--max-inflight','32','--mc-steps','30']))
            plan,rows,items = packed.inputs(None,None)
        for item,original in zip(items,batch.tasks(plan),strict=True):
            self.assertEqual(rows[item['ligand_row']],original.pop('ligand'))
            self.assertEqual({k:v for k,v in item.items() if k!='ligand_row'},original)
        self.assertEqual(len(items),64)
        self.assertEqual(len(rows),8)

    def test_final_index_uses_stream_and_candidate_not_candidate_alone(self):
        a = np.array([[0.,0.,0.],[4.,0.,0.]])
        pool = [(0,a,0,'a',4),(1,a[::-1],1,'b',5),(2,a+[0.,2.,0.],1,'b',4)]
        rows = screen.ranked_rows('t',42,pool,[[0,1],[1,0]])
        self.assertEqual([(r['rank'],r['task_id'],r['candidate_id']) for r in rows],[(1,'a',4),(2,'b',4)])

    def test_reject_wrong_width_unreleased_counters_and_retries(self):
        sample = dict(configuration=dict(backend='cuda',resident_mc=True,ordered_pair_gradients=True,
                      max_inflight=32,resident_stream_limit=32,verify_overlap=16,verify_overlap_receptors=4),
                      tasks=[dict(task_id='t',status='completed',attempts=1)],
                      accounting=dict(completed=1,pipeline_drained=True,credits_released=True),
                      scheduler_drain_samples=1,grid_cache=dict(build_failures=0),
                      scheduler_drain_max=dict(unfinished=0,running_batches=0,occupied_slots=0,
                                               grid_pins=0,pending_loads=0,work_bytes=0),
                      batches=dict(workspace_oom_splits=0))
        def check(m):
            report.check_batch(m,['t'],32,32,16)
        check(sample)
        for drain in ({},dict(grid_pins=0),dict(sample['scheduler_drain_max'],grid_pins=False)):
            with self.subTest(drain=drain), self.assertRaises(ValueError):
                check(dict(sample,scheduler_drain_max=drain))
        with self.assertRaises(ValueError):
            check(dict(sample,grid_cache=dict(build_failures=1)))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'warm').mkdir()
            path = root/'warm/batch_manifest.json'
            path.write_text(json.dumps(sample))
            report.check_run_batches(root,sample,['t'],32,32,16)
            bad_warm = dict(sample,batches=dict(workspace_oom_splits=0,grid_oom_exact_retries=1))
            path.write_text(json.dumps(bad_warm))
            with self.assertRaises(ValueError):
                report.check_run_batches(root,sample,['t'],32,32,16)
        explicit = copy.deepcopy(sample)
        explicit['batches'].update(workspace_oom_exact_retries=0,grid_oom_exact_retries=0)
        check(explicit)
        for field,k,value in [('configuration','max_inflight',5),('configuration','verify_overlap',8),
                               ('scheduler_drain_max','grid_pins',1),('accounting','credits_released',False),
                               ('batches','workspace_oom_splits',1),
                               ('batches','workspace_oom_exact_retries',1),
                               ('batches','grid_oom_exact_retries',1)]:
            bad = copy.deepcopy(sample)
            bad[field][k] = value
            with self.assertRaises(ValueError):
                check(bad)
        for key in ('workspace_oom_splits','workspace_oom_exact_retries','grid_oom_exact_retries'):
            for value in (None,False,True,-1,0.0,'0'):
                bad = copy.deepcopy(sample)
                bad['batches'][key] = value
                with self.assertRaises(ValueError):
                    check(bad)
        for missing_batches in (None,{}):
            bad = copy.deepcopy(sample)
            bad['batches'] = missing_batches
            with self.assertRaises(ValueError):
                check(bad)
        bad = copy.deepcopy(sample)
        del bad['batches']
        with self.assertRaises(ValueError):
            check(bad)
        sample['tasks'][0]['attempts'] = 2
        with self.assertRaises(ValueError):
            check(sample)

    def test_packed_flags_only_add_overlap_to_common_durable_policy(self):
        plan = dict(flags=['screen','--max-inflight','32','--ordered-pair-gradients'])
        control = packed.flags(plan,Path('library'),'A')
        self.assertEqual(control,plan['flags']+['--resume','--ligand-library','library','--resident-streams','32'])
        self.assertEqual(packed.flags(plan,Path('library'),'B'),
                         control+['--verify-overlap','16','--verify-overlap-receptors','4'])
        with self.assertRaises(ValueError):
            packed.flags(plan,Path('library'),'unknown')

    def test_incomplete_paired_run_never_produces_speed_report(self):
        import diversity_scale
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root/'attempts.jsonl'
            log.write_text('{}\n'*19)
            for digest in ('0'*64,report.sha(log)):
                with self.assertRaises(ValueError):
                    diversity_scale.report(root,root,root,root/'report',root,digest)
            self.assertFalse((root/'report').exists())

    def test_artifact_tampering_is_fatal(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            artifacts = []
            for name in ('poses.sdf','poses.pdbqt','scores.tsv'):
                (path/name).write_text(name)
                artifacts.append(dict(name=name,sha256=report.sha(path/name)))
            (path/'manifest.json').write_text(json.dumps(dict(artifacts=artifacts,effort={},poses=[])))
            (path/'empirical_pool.json').write_text('{}')
            report.signature(path)
            (path/'poses.sdf').write_text('changed')
            with self.assertRaises(ValueError):
                report.signature(path)
