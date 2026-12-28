import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
from casf_redock import search_flags, validate
from casf_redock_report import aggregate


class RedockTests(unittest.TestCase):
    def test_conservation_and_no_seed_independence(self):
        def item(target,before,selected,pool):
            return dict(status='evaluated',target=target,
                        sym=dict(input1=before,top1=selected,top3=selected,top9=selected,pool=pool))
        rows = [item(1,False,True,True),item(1,True,False,True),item(1,False,False,False),
                dict(status='failed',target=2)]
        result = aggregate(rows,'sym')
        self.assertEqual(result['targets'],1)
        self.assertIsNone(result['ci95_pp'])
        self.assertEqual((result['gains'],result['losses']),(1,1))
        self.assertEqual((result['hits']['top1'],result['ranking_miss'],result['pool_miss']),(1,1,1))

    def test_paired_seed_and_identity(self):
        from casf_redock_pairs import paired
        a = [dict(code=str(i),seed=42,target=i,dof=0,automorphisms=1,sym={'top1':False}) for i in (1,2)]
        b = [dict(x,sym={'top1':True}) for x in a]
        self.assertEqual(paired(a,b,'sym','top1')['ci95_pp'],(100.,100.))
        for tamper in (dict(seed=43),dict(target=2),dict(sym={'top1':1})):
            with self.assertRaises(ValueError):
                paired(a,[dict(b[0],**tamper),b[1]],'sym','top1')

    def test_explicit_budget_arms_do_not_mutate_default(self):
        base = search_flags(8)
        for width,cap in [(32,32),(32,128)]:
            arm = search_flags(width,cap)
            self.assertEqual(arm[arm.index('--exhaustiveness')+1],str(width))
            self.assertEqual(arm[arm.index('--local-evals')+1],str(cap))
        self.assertEqual(base,search_flags(8))
        with self.assertRaises(ValueError):
            search_flags(8,32)

    def test_rejects_wrong_work_backend_and_pose_identity(self):
        cfg = dict(seed=42,backend='cpu',cpu_threads=1,optimizer='opt00',exhaustiveness=8,
                   mc_steps_per_chain=30,local_max_evaluations=128,num_modes=9,search_execution='host-mc')
        effort = dict(chains_requested=8,mc_proposals_requested=240,total_evaluations=20,num_modes_written=1)
        pose = dict(rank=1,candidate_id=9,chain_id=2,proposal_index=3)
        cfg['empirical_policy'] = 'empirical-core-v1;report=final-rank1-intra-v1;pool=20;pre_rmsd=default'
        manifest = dict(configuration=cfg,objective=dict(scoring_profile='vina',reporting_mode='Docking'),status='completed',exit_code=0,cuda_execution=None,effort=effort,poses=[pose])
        pool = dict(pose_ranking='empirical-core-v1',pb_clash_polish=False,pre_rmsd_cutoff=2,candidates=[pose])
        self.assertEqual(validate(manifest,pool,42),effort)
        for change in (dict(configuration=dict(cfg,backend='cuda')),dict(poses=[dict(pose,chain_id=1)]),
                       dict(effort=dict(effort,mc_proposals_requested=0)),dict(poses=[])):
            with self.assertRaises(ValueError):
                validate(dict(manifest,**change),pool,42)
        with self.assertRaises(ValueError):
            validate(manifest,dict(pool,candidates=[pose,pose]),42)
