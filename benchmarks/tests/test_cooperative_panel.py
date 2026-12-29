import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
import cooperative_panel as panel
from conformer_axes import classify


class CooperativePanelTests(unittest.TestCase):
    def test_paired_target_deltas_and_failed_attempts(self):
        ids = ['a','b']
        def row(hit, status='ok'):
            return dict(status=status,common_output={'top1_success_2a':hit})
        baseline = {(c,s):row(c=='a') for c in ids for s in panel.SEEDS}
        arm = {(c,s):row(c=='b') for c in ids for s in panel.SEEDS}
        arm['b',42] = row(True,'search_error')
        result = panel.contrast(baseline,arm,ids,'top1_success_2a')
        self.assertEqual((result['gains'],result['losses'],result['delta_pp']),(4,5,-10))
        self.assertEqual((result['low_pp'],result['high_pp']),(-100,80))

    def test_local_depth_requires_identical_initial_cohorts(self):
        key = ('a',42)
        baseline = {panel.ARMS[0]: {key: {'cohort_sha256': 'a'}}}
        candidate = {panel.ARMS[0]: {key: {'cohort_sha256': 'b'}}}
        with self.assertRaisesRegex(ValueError,'start mismatch'):
            list(panel.summarize(candidate,['a'],baseline))

    def test_conformer_axes_distinguish_order_direction_and_graph_drift(self):
        edges = [(0,1),(1,2)]
        source = edges,{},{}
        self.assertEqual(classify(source,source),'same')
        self.assertEqual(classify(source,(edges[::-1],{},{})),'reordered')
        self.assertEqual(classify(source,([(1,0),(1,2)],{},{})),'reversed')
        for bad in [([(0,1),(0,2)],{},{}),(edges,{'type':1},{}),(edges,{},{(0,1):'double'})]:
            with self.assertRaises(ValueError):
                classify(source,bad)

    def test_flexibility_keeps_target_seed_blocks_and_full_panel(self):
        raw = {(c,s):dict(fixture_torsions=n, status='ok',measured_joint_evaluations=128,
                          local_solves=1,local_terminations={},local_errors=0,search_ms=1.,
                          common_output=dict(top1_success_2a=True,topk_success_2a=True,top1_valid_success_2a=True))
               for c,n in [('a',7),('b',8)] for s in panel.SEEDS}
        inp = {panel.ARMS[0]:raw}
        groups = list(panel.by_flexibility(inp,['a','b']))
        self.assertEqual([(g['torsion_group'],g['planned']) for g in groups],[('all',10),('0-7',5),('8+',5)])
        raw['a',42]['fixture_torsions']=8
        with self.assertRaisesRegex(ValueError,'inconsistent flexibility'):
            list(panel.by_flexibility(inp,['a','b']))

    def test_cooperative_depth_seal_binds_binary_and_every_shard(self):
        import json
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import cooperative_depth as depth
        with TemporaryDirectory() as folder:
            root = Path(folder)
            binary, shard, seal = root/'bench',root/'a.jsonl',root/'seal.json'
            binary.write_bytes(b'bench')
            shard.write_bytes(b'sample')
            seal.write_text(json.dumps({p.name:depth.sha(p) for p in (binary,shard)}))
            digest = depth.sha(seal)
            with patch.object(depth,'BINARY',depth.sha(binary)):
                depth.verify(root,digest)
                shard.write_bytes(b'different')
                with self.assertRaisesRegex(ValueError,'content drift'):
                    depth.verify(root,digest)
                binary.write_bytes(b'other')
                with self.assertRaisesRegex(ValueError,'binary drift'):
                    depth.verify(root,digest)

    def test_cooperative_depth_only_changes_local_cap(self):
        import cooperative_depth as depth
        a,b = [depth.command('bench','fixtures',Path('out'),'target',n) for n in (64,192)]
        self.assertEqual([(x,y) for x,y in zip(a,b,strict=True) if x!=y],[('64','192')])
        self.assertEqual(a[a.index('--budgets')+1],'32768')
        self.assertEqual(a[a.index('--seeds')+1],'42,43,44,45,46')

    def test_missing_shards_fail_before_statistics(self):
        with self.assertRaisesRegex(ValueError,'incomplete panel'):
            panel.read_panel(Path(__file__).parent,Path('.'),['missing'])

    def test_proposal_summary_preserves_legacy_columns_and_reports_adaptive_bfgs(self):
        def make_rows(work=None):
            return {('a',s):dict(status='ok',measured_joint_evaluations=128,local_solves=2,
                                 local_terminations={},local_errors=0,search_ms=1.,
                                 proposal_work=work,
                                 common_output=dict(top1_success_2a=True,topk_success_2a=True,
                                                    top1_valid_success_2a=True))
                    for s in panel.SEEDS}

        legacy = {
            panel.ARMS[0]: make_rows(),
            'mc-stale-depth-v1': make_rows(dict(scaled_torsions=0,adjacent_pairs=0,
                                                shortened_solves=3,rigid_phase_proposals=0)),
        }
        legacy_rows = {r['arm']: r for r in panel.summarize(legacy, ['a'])}
        self.assertEqual(legacy_rows['mc-stale-depth-v1']['control'], panel.ARMS[0])
        self.assertEqual(legacy_rows['mc-stale-depth-v1']['shortened_solves'], 15)
        self.assertNotIn('adaptive_shortened_solves', legacy_rows['mc-stale-depth-v1'])

        ch45 = {
            panel.ARMS[0]: make_rows(),
            panel.ADAPTIVE_BFGS: make_rows(dict(scaled_torsions=0,adjacent_pairs=0,
                                                shortened_solves=0,rigid_phase_proposals=0,
                                                adaptive_shortened_solves=4)),
        }
        ch45_rows = {r['arm']: r for r in panel.summarize(ch45, ['a'])}
        self.assertEqual(ch45_rows[panel.ADAPTIVE_BFGS]['control'], panel.ARMS[0])
        self.assertEqual(ch45_rows[panel.ADAPTIVE_BFGS]['adaptive_shortened_solves'], 20)
        self.assertEqual(ch45_rows[panel.ARMS[0]]['adaptive_shortened_solves'], 0)
