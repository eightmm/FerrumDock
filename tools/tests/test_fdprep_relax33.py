"""Q33 state-library MMFF94s policy and synthetic conformer checks."""
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_cli as cli
import fdprep_diversity as diversity
import fdprep_relax as relax
import fdprep_state_library as library
import fdprep_states as states
import meeko_offline as pi


BINARY = Path(os.environ.get('FDPREP_BINARY', Path(__file__).resolve().parents[2]
                             / 'target/release/ferrumdock'))
try:
    PINNED = all(version(k) == v for k, v in pi.PINNED.items())
except PackageNotFoundError:
    PINNED = False


class RelaxPolicyTests(unittest.TestCase):
    def test_both_parsers_default_to_none_and_only_accept_mmff94s(self):
        args = ['input.smi', '-o', 'out']
        for parse in (library._arguments, lambda argv: cli.arguments(['state-library', *argv])):
            self.assertEqual(parse(args).conformer_relax, 'none')
            self.assertEqual(parse(args + ['--conformer-relax', 'mmff94s']).conformer_relax, 'mmff94s')
            with patch('sys.stderr'), self.assertRaises(SystemExit):
                parse(args + ['--conformer-relax', 'uff'])

    def test_selection_limits_and_both_parsers(self):
        args = ['input.smi', '-o', 'out']
        for parse in (library._arguments, lambda argv: cli.arguments(['state-library', *argv])):
            self.assertIsNone(parse(args).conformer_pool)
            self.assertEqual(parse(args + ['--conformer-pool', 'auto']).conformer_pool, 'auto')
        for bad in ['bad', '0', '7', '129']:
            with self.assertRaisesRegex(ValueError, 'conformer-pool'):
                diversity.budget(bad, 8, None)
        self.assertEqual(diversity.budget('128', 8, None), 128)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/'test.smi'
            source.write_text('CCO ethanol\n')
            stage = Path(tmp)/'out'
            stage.mkdir()
            for opts in ({}, {'conformer_relax':'mmff94s', 'conformer_rmsd':0}):
                with self.assertRaisesRegex(ValueError, 'conformer-pool requires'):
                    library.build_state_library(source, stage, sys.executable, Mock(), conformer_pool='16', **opts)

    def test_api_rejects_unknown_method_before_preparation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'test.smi'
            source.write_text('CCO\n')
            stage = root / 'stage'
            stage.mkdir()
            with self.assertRaisesRegex(ValueError, 'conformer-relax'):
                library.build_state_library(source, stage, sys.executable, Mock(), conformer_relax='uff')
            self.assertFalse(list(stage.iterdir()))


@unittest.skipUnless(PINNED, 'requires pinned RDKit and Meeko')
class RelaxChemistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pi.load_backend()

    def test_hybrid_energy_window_and_failed_export_do_not_suppress_fallback(self):
        mol = pi.Chem.MolFromSmiles('CC')
        xyz = [[(0.,0.,0.),(d,0.,0.)] for d in (1.,1.1,3.,9.,4.)]
        def select(accepted=None):
            return list(diversity.select(mol, [0.,0.,1.,10.001,10.], xyz,
                                         library.kabsch_rmsd, 4, .5, accepted))
        self.assertEqual(select(), [0,4,2])
        self.assertEqual(select(lambda i: i!=0), [0,1,4,2])
        with self.assertRaisesRegex(ValueError, 'invalid conformer pool'):
            list(diversity.select(mol,[math.nan],xyz[:1],library.kabsch_rmsd,1,.5))

    @unittest.skipUnless(BINARY.is_file(), 'requires built ferrumdock')
    def test_hybrid_live_receipts_per_state_cap_replay_and_no_padding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'test.smi'
            source.write_text('CCO rigid\nCCCCCCC mobile\n')
            def build(name):
                args = cli.arguments(['state-library', str(source), '-o', str(root/name),
                                      '--binary', str(BINARY), '--conformers', '4',
                                      '--conformer-pool','auto','--conformer-relax','mmff94s'])
                return json.loads((cli.run(args)/library.RECEIPT_NAME).read_text())
            receipt = build('first')
            self.assertEqual(receipt, build('second'))
            self.assertEqual(receipt['options']['selection'], diversity.POLICY)
            self.assertEqual([p['attempts_per_state'] for p in receipt['parents']], [[16],[64]])
            self.assertEqual([p['prepared_rows'] for p in receipt['parents']], [1,4])
            attempts = receipt['records'] + receipt['unselected'] + receipt['rejected']
            self.assertEqual(len(attempts), receipt['counts']['attempts_total'])
            self.assertEqual(len({r['task_id'] for r in attempts}), 80)
            self.assertEqual(len({r['seed'] for r in attempts}), 80)
            for pid in ('rigid','mobile'):
                selected = [r for r in receipt['records'] if r['parent_id']==pid]
                floor = min(r['relaxation']['energy_after'] for r in attempts if r['parent_id']==pid)
                self.assertEqual(selected[0]['relaxation']['energy_after'], floor)
                self.assertTrue(all(r['relaxation']['energy_after']<=floor+10 for r in selected))
            source.write_text('CC(O)F stereo\n')
            (root/'empty').mkdir()
            with self.assertRaisesRegex(ValueError, 'per-parent cap'):
                library.build_state_library(source, root/'empty', str(BINARY),
                                            Mock(), enumerate_stereo=True, conformer_pool='128',
                                            conformer_relax='mmff94s')

    def test_deterministic_all_atom_relaxation_preserves_state(self):
        for smiles in ('C[C@H](O)F', 'C/C=C/Cl', 'C/C=N/[H]', 'C[NH3+]', 'c1ccoc1'):
            with self.subTest(smiles=smiles):
                state = pi.Chem.MolFromSmiles(smiles)
                block = states.embed(state, 42)
                report = relax.attempt()
                result = relax.relax(block, state, report)
                second = relax.attempt()
                self.assertEqual(relax.relax(block, state, second), result)
                self.assertEqual(second, report)
                self.assertTrue(report['converged'])
                self.assertLess(report['energy_after'], report['energy_before'])
                self.assertEqual(states.identity(states.source_molecule(result, '.sdf')),
                                 states.identity(state))
                before = pi.Chem.MolFromMolBlock(block.decode(), removeHs=False)
                after = pi.Chem.MolFromMolBlock(result.decode(), removeHs=False)
                self.assertEqual(before.GetNumAtoms(), after.GetNumAtoms())
                self.assertTrue(any(
                    math.dist(before.GetConformer().GetAtomPosition(a.GetIdx()),
                              after.GetConformer().GetAtomPosition(a.GetIdx())) > 0.001
                    for a in before.GetAtoms() if a.GetAtomicNum() == 1))

    def test_incomplete_symmetry_is_not_used_for_deduplication(self):
        mol = pi.Chem.MolFromSmiles('c1ccccc1')
        with patch.object(library, 'MAX_AUTOMORPHISMS', 12):
            self.assertEqual(len(library._heavy_automorphisms(mol)), 12)
        with patch.object(library, 'MAX_AUTOMORPHISMS', 11):
            with self.assertRaisesRegex(ValueError, 'symmetry exceeds'):
                library._heavy_automorphisms(mol)

    def test_missing_parameters_and_fragmented_input(self):
        state = pi.Chem.MolFromSmiles('CB(O)O')
        with self.assertRaisesRegex(ValueError, 'missing MMFF94s parameters'):
            relax.relax(states.embed(state, 42), state, relax.attempt())
        salt = pi.Chem.MolFromSmiles('CCO.C')
        explicit = pi.Chem.AddHs(salt)
        pi.AllChem.EmbedMolecule(explicit, randomSeed=42)
        block = pi.Chem.MolToMolBlock(explicit).encode('ascii')
        with self.assertRaisesRegex(ValueError, 'single connected'):
            relax.relax(block, salt, relax.attempt())

    def test_nonconvergence_and_nonfinite_energies(self):
        state = pi.Chem.MolFromSmiles('CCO')
        block = states.embed(state, 42)
        for status, energies, reason in (
                (1, [4., 2.], 'did not converge'),
                (0, [4., 5.], 'energy increased'),
                (0, [math.nan], 'nonfinite MMFF94s energy'),
                (0, [4., math.inf], 'nonfinite MMFF94s energy')):
            with self.subTest(reason=reason):
                force = Mock()
                force.CalcEnergy.side_effect = energies
                force.Minimize.return_value = status
                report = relax.attempt()
                with patch.object(pi.AllChem, 'MMFFGetMoleculeForceField', return_value=force):
                    with self.assertRaisesRegex(ValueError, reason):
                        relax.relax(block, state, report)
                json.dumps(report, allow_nan=False)
                if status:
                    self.assertFalse(report['converged'])
                    self.assertEqual(report['energy_after'], 2.)

    def test_geometry_drift_even_with_unchanged_stereo_tags(self):
        for smiles in ('C[C@H](O)F', 'C/C=C/Cl', 'CCO'):
            with self.subTest(smiles=smiles):
                state = pi.Chem.MolFromSmiles(smiles)
                block = states.embed(state, 42)

                def force_field(mol, *args, **kwargs):
                    conf = mol.GetConformer()
                    if smiles == 'CCO':
                        conf.SetAtomPosition(0, (math.nan, 0., 0.))
                    elif smiles == 'C/C=C/Cl':
                        # Turn the terminal substituent and H around the double bond.
                        center = conf.GetAtomPosition(2)
                        for atom in mol.GetAtomWithIdx(2).GetNeighbors():
                            i = atom.GetIdx()
                            if i != 1:
                                conf.SetAtomPosition(i, center * 2 - conf.GetAtomPosition(i))
                    else:
                        for i in range(mol.GetNumAtoms()):
                            x, y, z = conf.GetAtomPosition(i)
                            conf.SetAtomPosition(i, (-x, y, z))
                    force = Mock()
                    force.CalcEnergy.return_value = 1.
                    force.Minimize.return_value = 0
                    return force

                with patch.object(pi.AllChem, 'MMFFGetMoleculeForceField', side_effect=force_field):
                    with self.assertRaisesRegex(ValueError, '3D stereochemistry|nonfinite'):
                        relax.relax(block, state, relax.attempt())

    def test_roundtrip_rejects_changed_charge_and_connectivity(self):
        state = pi.Chem.MolFromSmiles('CCO')
        block = states.embed(state, 42)
        write = pi.Chem.MolToMolBlock
        for change in ('charge', 'bond'):
            with self.subTest(change=change):
                def corrupt(mol):
                    edited = pi.Chem.RWMol(mol)
                    if change == 'charge':
                        edited.GetAtomWithIdx(2).SetFormalCharge(1)
                    else:
                        edited.RemoveBond(0, 1)
                    return write(edited)

                with patch.object(pi.Chem, 'MolToMolBlock', side_effect=corrupt):
                    with self.assertRaisesRegex(ValueError, 'charge|connected|connectivity'):
                        relax.relax(block, state, relax.attempt())

    def test_roundtrip_rejects_inverted_stereochemistry(self):
        state = pi.Chem.MolFromSmiles('C[C@H](O)F')
        block = states.embed(state, 42)
        write = pi.Chem.MolToMolBlock

        def mirror(mol):
            conf = mol.GetConformer()
            for i in range(mol.GetNumAtoms()):
                x, y, z = conf.GetAtomPosition(i)
                conf.SetAtomPosition(i, (-x, y, z))
            return write(mol)

        with patch.object(pi.Chem, 'MolToMolBlock', side_effect=mirror):
            with self.assertRaisesRegex(ValueError, 'SDF round trip changed .*stereochemistry'):
                relax.relax(block, state, relax.attempt())

    def test_all_failed_attempts_leave_no_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'unsupported.smi'
            source.write_text('CB(O)O boron\n')
            stage = root / 'stage'
            stage.mkdir()
            ligand = Mock()
            with self.assertRaisesRegex(ValueError, 'zero prepared conformers .*missing MMFF94s'):
                library.build_state_library(source, stage, sys.executable, ligand,
                                            conformers=2, conformer_relax='mmff94s')
            ligand.assert_not_called()
            self.assertFalse(list(stage.iterdir()))

    @unittest.skipUnless(BINARY.is_file(), 'requires built ferrumdock')
    def test_cli_receipts_keep_all_attempts_and_default_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'parents.smi'
            source.write_text('C[C@H](O)F chiral\nC/C=C/Cl alkene\n')

            def build(name, *options):
                args = cli.arguments(['state-library', str(source), '-o', str(root / name),
                                      '--binary', str(BINARY), '--conformers', '3', *options])
                return json.loads((cli.run(args) / library.RECEIPT_NAME).read_text())

            default = build('default')
            self.assertEqual(default, build('none', '--conformer-relax', 'none'))
            self.assertNotIn('relaxation', default['records'][0])
            real_relax = relax.relax

            def fail_first(block, state, report):
                if not failed:
                    failed.append(True)
                    raise ValueError('missing MMFF94s parameters')
                return real_relax(block, state, report)

            failed = []
            with patch.object(relax, 'relax', side_effect=fail_first) as run:
                receipt = build('relaxed', '--conformer-relax', 'mmff94s')
            self.assertEqual(run.call_count, 6)
            self.assertEqual(receipt['options']['relaxation'], relax.settings())
            self.assertEqual(receipt['counts']['prepared_rows'], 2)
            self.assertEqual(receipt['counts']['deduplicated'], 3)
            self.assertEqual(receipt['counts']['rejected'], 1)
            rejected = receipt['rejected'][0]
            self.assertEqual(rejected['task_id'], 'chiral__s000_c00')
            self.assertEqual(rejected['relaxation']['error'], rejected['reason'])
            self.assertIsNone(rejected['relaxation']['energy_after'])
            self.assertEqual(receipt['records'][0]['task_id'], 'chiral__s000_c01')
            for row in receipt['records'] + receipt['deduplicated']:
                self.assertTrue(row['relaxation']['converged'])
                self.assertTrue(math.isfinite(row['relaxation']['energy_after']))
            first = receipt['records'][0]
            state = pi.Chem.MolFromSmiles(first['isomeric_smiles'])
            block = relax.relax(states.embed(state, first['seed']), state, relax.attempt())
            self.assertEqual(first['input_sha256'], pi.sha256(block))
