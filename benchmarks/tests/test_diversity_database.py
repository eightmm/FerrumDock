import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
try:
    import diversity_db_report as audit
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
