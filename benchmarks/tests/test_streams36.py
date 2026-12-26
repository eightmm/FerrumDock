import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import numpy as np
    from rdkit import Chem, rdBase
except ImportError:
    np = None


@unittest.skipIf(np is None, 'RDKit and NumPy required')
class StreamsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'empirical_scoring'))
        try:
            import streams36
            from frozen24 import TERMS
            cls.s, cls.terms = streams36, TERMS
        finally:
            sys.path.pop(0)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.binary = self.root / 'binary'
        self.binary.write_text('mock')
        self.out = self.root / 'out'
        self.block = self.root / 'pb1'
        self.block.mkdir()
        self.panel = self.root / 'panel.json'
        self.s.write(self.panel, dict(targets={}))
        for name, value in [('PANEL', self.panel), ('BLOCKS', {'pb1': (2, 1)})]:
            p = patch.object(self.s, name, value)
            p.start()
            self.addCleanup(p.stop)
        (self.block / 'roster.csv').write_text('target,eligible\nT_X,1\nY,0\n')
        receptor = self.root / 'receptor.fdmol'
        box = self.root / 'box.json'
        self.s.write(box, dict(center=[1, 2, 3], size=[20, 20, 20]))
        selected = []
        for path in [receptor, *(self.root / f'ligand{i}.fdmol' for i in range(4))]:
            path.write_text(path.name)
            path.with_suffix('.pdbqt').write_text(path.stem)
            if path != receptor:
                receipt = dict(fdmol_sha256=self.s.sha(path),
                               pdbqt_sha256=self.s.sha(path.with_suffix('.pdbqt')),
                               isomeric_smiles='CCO', formal_charge=0, torsions=1,
                               rdkit_index_to_serial={'0': 3, '1': 1, '2': 2})
                selected.append(dict(path=str(path), receipt=receipt, serials=[3, 1, 2]))
        meta = dict(receptor=str(receptor), box=str(box), receptor_sha=self.s.sha(receptor),
                    box_sha=self.s.sha(box), smiles='CCO', source_serials=[1, 2, 3], selected=selected)
        self.prepared = {'T_X': meta}
        plan = dict(prepared=self.prepared, flags=self.s.FLAGS, binary=self.s.sha(self.binary),
                    panel=self.s.sha(self.panel), rdkit=rdBase.rdkitVersion, pb2=True)
        self.s.write(self.block / 'plan.json', plan)
        self.prior = list(self.s.tasks(self.prepared, self.s.PRIOR))
        self.s.write(self.block / 'all.json', dict(tasks=self.prior))
        self.batch(self.block / 'all', self.prior)
        self.reseal()

    def reseal(self):
        hashes = {t['task_id']: self.s.hashes(self.block / 'all/tasks' / t['task_id'])
                  for t in self.prior}
        seal = dict(hashes=hashes, plan=self.s.sha(self.block / 'plan.json'), wall=1)
        (self.block / 'all.seal.json').write_text(json.dumps(seal))

    def batch(self, folder, tasks):
        rows = []
        for task in tasks:
            key, seed = task['task_id'], task['seed']
            path = folder / 'tasks' / key
            path.mkdir(parents=True)
            mol = Chem.MolFromSmiles('CCO')
            conf = Chem.Conformer(3)
            for i, pos in enumerate([(0., 0., 0.), (1., 0., 0.), (1., 1., 0.)]):
                conf.SetAtomPosition(i, pos)
            mol.AddConformer(conf)
            mol.SetProp('FERRUMDOCK_MOLECULE_ID', 'T_X')
            mol.SetProp('FERRUMDOCK_CANDIDATE_ID', '0')
            mol.SetProp('FERRUMDOCK_EXECUTION', f'backend=cuda optimizer=opt00 seed={seed}')
            mol.SetProp('FERRUMDOCK_ATOM_SERIAL_MAP', '1:3,2:1,3:2')
            sdf = path / 'poses.sdf'
            with Chem.SDWriter(str(sdf)) as writer:
                writer.write(mol)
            raw = [dict(candidate_id=i, feasible=True, polished=False, core_v1_score=0.,
                        raw_terms=dict.fromkeys(self.terms, 0.),
                        heavy_coords=[[1., 0., 0.], [1., 1., 0.], [0., 0., 0.]])
                   for i in range(20)]
            self.s.write(path / 'empirical_pool.json', dict(heavy_serials=[1, 2, 3], candidates=raw))
            cfg = dict(seed=seed, backend='cuda', optimizer='opt00', exhaustiveness=256,
                       cuda_mapping='ordered-pair-warp4-per-chain', mc_steps_per_chain=30,
                       local_max_evaluations=128, num_modes=9)
            effort = dict(chains_requested=256, chains_completed=250, mc_proposals_requested=7680,
                          mc_proposals_completed=7500, total_evaluations=8000, num_modes_written=9)
            inputs = {role: dict(fdmol_path=task[role], fdmol_sha256=self.s.sha(Path(task[role])),
                                 pdbqt_sha256=self.s.sha(Path(task[role]).with_suffix('.pdbqt')))
                      for role in ('ligand', 'receptor')}
            inputs['ligand'].update(molecule_id='T_X', active_torsion_count=1)
            manifest = dict(status='completed', configuration=cfg, effort=effort, inputs=inputs,
                            objective=dict(scoring_profile='vina'),
                            box=dict(source='box-json', center_angstrom=[1, 2, 3], size_angstrom=[20]*3),
                            poses=[dict(candidate_id=i) for i in range(9)],
                            artifacts=[dict(name=sdf.name, sha256=self.s.sha(sdf))])
            self.s.write(path / 'manifest.json', manifest)
            rows.append(dict(task_id=key, seed=seed, ligand=task['ligand'], receptor=task['receptor'],
                             artifact_dir='tasks/' + key, status='completed', evaluations_complete=True,
                             total_evaluations=8000, modes_written=9))
        config = dict(backend='cuda', ordered_pair_gradients=True, pose_ranking='empirical-core-v1',
                      pose_ranking_pool=20, dump_empirical_pool=True, resident_mc=True)
        accounting = dict(tasks_total=len(tasks), completed=len(tasks), failed=0, cancelled=0,
                          pipeline_drained=True, credits_released=True)
        self.s.write(folder / 'batch_manifest.json', dict(tasks=rows, configuration=config,
                                                          accounting=accounting))

    def fake_run(self, cmd, **kwargs):
        self.assertEqual(cmd[:-4], [self.binary, *self.s.FLAGS])
        self.assertTrue(kwargs['check'])
        self.batch(cmd[-1], self.s.read(cmd[-3])['tasks'])

    def test_missing_streams_and_merged_seal(self):
        with patch.object(self.s.subprocess, 'run', side_effect=self.fake_run) as run:
            self.s.main(self.binary, self.root, self.out)
        self.assertEqual(run.call_count, 2)
        extra = self.s.read(self.out / 'extra.json')['tasks']
        self.assertEqual(self.s.read(self.out / 'warm.json')['tasks'], extra[:5])
        self.assertEqual([(r['task_id'], r['seed']) for r in extra],
                         [(f'T_X_s{s}_r{j}_c{c}', s + 1000*j) for s in range(42, 47)
                          for j, c in [(1, 2), (1, 3), (3, 1), (3, 2)]])
        seal = self.s.read(self.out / 'all.seal.json')
        self.assertEqual(seal['plan'], self.s.sha(self.out / 'plan.json'))
        old = self.s.read(self.block / 'all.seal.json')['hashes']
        new = self.s.read(self.out / 'extra.seal.json')['hashes']
        self.assertEqual(seal['hashes'], old | new)
        self.assertEqual(len(seal['hashes']), 55)
        for key, digest in seal['hashes'].items():
            self.assertEqual(self.s.hashes(self.out / 'all/tasks' / key), digest)
        for seed in range(42, 47):
            for a in (1, 2, 3):
                for j, c in enumerate((0, a, 0, a)):
                    self.assertIn(f'T_X_s{seed}_r{j}_c{c}', seal['hashes'])

    def test_preflight_blocks_input_and_archive_drift(self):
        path = self.block / 'all/tasks' / self.prior[0]['task_id']
        for file in [self.binary, self.root / 'box.json', self.root / 'receptor.pdbqt',
                     self.root / 'ligand2.fdmol', path / 'empirical_pool.json',
                     path / 'poses.sdf', self.block / 'all.json']:
            with self.subTest(file=file):
                original = file.read_bytes()
                file.write_bytes(original.replace(b'T_X_s42', b'T_X_s47')
                                 if file.name == 'all.json' else original + b' ')
                try:
                    with self.assertRaises(ValueError):
                        self.s.preflight(self.binary, self.root)
                finally:
                    file.write_bytes(original)

    def test_resealed_wrong_seed_or_native_mapping(self):
        path = self.block / 'all/tasks' / self.prior[0]['task_id']
        manifest = path / 'manifest.json'
        m = self.s.read(manifest)
        m['configuration']['seed'] += 1000
        manifest.write_text(json.dumps(m))
        self.reseal()
        with self.assertRaisesRegex(ValueError, 'configuration'):
            self.s.preflight(self.binary, self.root)
        m['configuration']['seed'] -= 1000
        sdf = path / 'poses.sdf'
        sdf.write_text(sdf.read_text().replace('1:3,2:1,3:2', '1:3,2:2,3:1'))
        m['artifacts'][0]['sha256'] = self.s.sha(sdf)
        manifest.write_text(json.dumps(m))
        self.reseal()
        with self.assertRaisesRegex(ValueError, 'native atom mapping'):
            self.s.preflight(self.binary, self.root)

    def test_failed_batch_has_no_merged_seal(self):
        def fail(cmd, **kwargs):
            self.fake_run(cmd, **kwargs)
            if cmd[-1].name == 'extra':
                file = cmd[-1] / 'batch_manifest.json'
                batch = self.s.read(file)
                batch['tasks'][0]['task_id'] = batch['tasks'][1]['task_id']
                file.write_text(json.dumps(batch))

        with patch.object(self.s.subprocess, 'run', side_effect=fail):
            with self.assertRaisesRegex(ValueError, 'task roster'):
                self.s.main(self.binary, self.root, self.out)
        self.assertFalse((self.out / 'all.seal.json').exists())
