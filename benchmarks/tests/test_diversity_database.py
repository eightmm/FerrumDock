import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
try:
    import diversity_db_report as audit
    import pyarrow as pa
except ModuleNotFoundError as exc:
    if exc.name not in ('numpy','pyarrow'):
        raise
    audit = None


@unittest.skipIf(audit is None,'needs PyArrow readback environment')
class DatabaseAudit(unittest.TestCase):
    def fixture(self):
        files = {key:key for key in ('poses_sdf','poses_pdbqt','scores_tsv')}
        artifacts = [dict(name=audit.FILES[k],sha256=hashlib.sha256(v.encode()).hexdigest()) for k,v in files.items()]
        files['manifest_json'] = json.dumps(dict(status='completed',exit_code=0,poses=[dict(candidate_id=11)],
            effort={},artifacts=artifacts,configuration=dict(seed=42),cuda_execution=None,
            inputs={k:dict(fdmol_sha256=k) for k in ('ligand','receptor')}))
        files['empirical_pool_json'] = json.dumps(dict(pose_ranking='empirical-core-v1',
            candidates=[dict(candidate_id=10),dict(candidate_id=11)]))
        return files

    def manifest_edit(self,files,path,value):
        data = json.loads(files['manifest_json'])
        node = data
        for key in path[:-1]:
            if node.get(key) is None:
                node[key] = {}
            node = node[key]
        node[path[-1]] = value
        return dict(files,manifest_json=json.dumps(data))

    def test_task_manifest_drift_changes_record(self):
        f = self.fixture()
        old = audit.validate(f)
        for path in (('box','center'),('objective','grid_spacing'),('configuration','config_sha256'),
                     ('inputs','receptor','molecule_id'),('code_build','profile'),('cuda_execution','device')):
            with self.subTest(path=path):
                self.assertNotEqual(old,audit.validate(self.manifest_edit(f,path,'other')))

    def test_only_timings_may_differ(self):
        f = self.manifest_edit(self.fixture(),('cuda_execution','ptx_sha256'),'p')
        first = self.manifest_edit(self.manifest_edit(f,('timing_ms','total_ms'),1.0),('cuda_execution','kernel_ms'),2.0)
        second = self.manifest_edit(self.manifest_edit(f,('timing_ms','total_ms'),3.0),('cuda_execution','kernel_ms'),4.0)
        self.assertEqual(audit.validate(first),audit.validate(second))
        for path in [('cuda_execution','timeout_ms'), ('configuration','audit')]:
            self.assertNotEqual(audit.validate(self.manifest_edit(f,path,False)),
                                audit.validate(self.manifest_edit(f,path,0)))

    def database_rows(self,**changes):
        f = self.fixture()
        f = self.manifest_edit(f,('poses',),[dict(candidate_id=11,reported_score=-6.924675)])
        f = self.manifest_edit(f,('effort','total_evaluations'),7)
        row = dict(task_id='t',status='completed',failure_kind='',message='',best_score=-6.9246751,
                   modes_written=1,total_evaluations=7,**f)
        row.update(changes)
        with tempfile.TemporaryDirectory() as tmp:
            audit.pq.write_table(pa.Table.from_pylist([row]),Path(tmp)/'results.parquet')
            return list(audit.rows(Path(tmp),True))

    def test_database_columns_must_match_manifest(self):
        self.assertEqual([key for key,_ in self.database_rows()],['t'])
        for changes in (dict(best_score=-6.924677),dict(best_score=None),dict(best_score=float('nan')),
                        dict(failure_kind='no_valid_pose'),dict(message='late failure')):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                self.database_rows(**changes)

    def test_packed_tasks_are_derived_from_the_sealed_plan(self):
        ligand = dict(arms={'diverse2':[0,1]*4},selected=[dict(path='first'),dict(path='second')],
                      receptor='protein',box='box')
        meta = dict(plan=dict(prepared={'x':ligand},seeds=[42]), rows=['first','second'])
        expected = [dict(task_id=f'x_s42_r{i}_c{i%2}',receptor='protein',box_json='box',
                         seed=42+1000*i,ligand_row=i%2) for i in range(8)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def write(name, rows):
                (root/name).write_bytes(json.dumps(dict(tasks=rows)).encode())
            write('warm.json',expected[:5])
            write('all.json',expected)
            self.assertEqual(audit.packed_tasks(root,meta),expected)
            for name,rows in [('warm.json',expected[:5]),('all.json',expected)]:
                for field,value in [('ligand_row',1),('ligand_row',False),('box_json','other'),('seed',43)]:
                    with self.subTest(name=name,field=field,value=value),self.assertRaises(ValueError):
                        write(name,[{**rows[0],field:value},*rows[1:]])
                        audit.packed_tasks(root,meta)
                    write(name,rows)
            with self.assertRaises(ValueError):
                audit.packed_tasks(root,dict(meta,rows=['second','first']))

    def test_full_pool_not_just_stored_winners(self):
        f = self.fixture()
        old = audit.validate(f)
        self.assertEqual(old['seed'],42)
        data = json.loads(f['empirical_pool_json'])
        data['candidates'][0]['candidate_id'] = 5
        f['empirical_pool_json'] = json.dumps(data)
        self.assertNotEqual(old['hashes'],audit.validate(f)['hashes'])

    def test_missing_duplicate_or_mismatched_pose_rejected(self):
        for candidates in ([],[1],[11,11]):
            f = self.fixture()
            f['empirical_pool_json'] = json.dumps(dict(pose_ranking='empirical-core-v1',
                candidates=[dict(candidate_id=i) for i in candidates]))
            with self.assertRaises(ValueError):
                audit.validate(f)
        f = self.fixture()
        f['poses_pdbqt'] += 'x'
        with self.assertRaises(ValueError):
            audit.validate(f)
