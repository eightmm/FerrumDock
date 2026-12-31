from contextlib import redirect_stdout
from io import StringIO
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'empirical_scoring'))
import strict_panel
from strict_panel import compare


class StrictPanelTests(unittest.TestCase):
    raw = ('numerics=cpp-search-audit\ncpu_workers=8\n'
           'cpu_mc rng=mt19937-boost182-gcc-v1 seed=42 chains=8 probe_steps=None Work { proposals: 16000, '
           'accepted: 3000, extra_solves: 10, search_calls: 400000, refinement_calls: 51, score_calls: 2 }\n'
           'finalization=vina127 margin=0.0001 slope=1000000 energy_range=100 outside=1 total=2 best_penalty=0\n'
           'rank=1 affinity=-3.0015 penalty=0 coords=[[2.0005, 0, 1], [4, 1, 3]]\n'
           'outside_energy_range=2 affinity=150 penalty=151\n')
    atoms = {1: (('C', 'C'), (4, 1, 3)), 2: (('O', 'OA'), (2, 0, 1))}

    def test_compare_serials_not_dict_iteration_and_keep_energy_range(self):
        result = compare(self.raw, {2: None, 1: None}, [(self.atoms, -3.002)])
        self.assertEqual((result['finalization_total'], result['rust_modes'], result['all_match']), (2, 1, 1))
        self.assertIsNone(result['first_output_difference'])
        for score in (-3.003, -3.0):
            mismatch = compare(self.raw, {2: None, 1: None}, [(self.atoms, score)])
            self.assertEqual(mismatch['first_output_difference'], 1)
        missing = compare(self.raw, {2: None, 1: None}, [(self.atoms, -3.002)] * 2)
        self.assertEqual(missing['first_output_difference'], 2)

    def test_reject_prefix_wrong_numerics_and_invalid_coordinates(self):
        for old, new in [('None', '16'), ('cpp-search-audit', 'cpp-order'), ('2.0005', 'NaN'),
                         ('2.0005, 0, 1', '2.0005, 0'), ('rank=1', 'rank=2')]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                compare(self.raw.replace(old, new), {2: None, 1: None}, [(self.atoms, -3.002)])

    def test_reject_incomplete_or_inconsistent_records(self):
        lines = self.raw.splitlines(keepends=True)
        for raw in (''.join(lines[:-1]), self.raw[:-1], self.raw + lines[-1],
                    self.raw + 'task=0 error=failed\n', self.raw + lines[2]):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                compare(raw, {2: None, 1: None}, [(self.atoms, -3.002)])
        for old, new in [('cpu_mc', 'cuda_resident_mc_host_refine'), ('cpu_workers=8', 'cpu_workers=1'),
                         ('outside_energy_range=2', 'outside_energy_range=1'), ('affinity=150', 'affinity=5'),
                         ('penalty=151', 'penalty=nan'), ('outside=1', 'outside=0'), ('best_penalty=0', 'best_penalty=1'),
                         ('energy_range=100', 'energy_range=10'), ('total=2', 'total=1'),
                         ('proposals: 16000', 'proposals: 16001'), ('accepted: 3000', 'accepted: 16001'),
                         ('extra_solves: 10', 'extra_solves: 0'), ('search_calls: 400000', 'search_calls: 1'),
                         ('refinement_calls: 51', 'refinement_calls: 0'), ('score_calls: 2', 'score_calls: 1'),
                         ('accepted: 3000, ', ''), ('accepted: 3000', 'accepted: 3000, accepted: 1')]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                compare(self.raw.replace(old, new), {2: None, 1: None}, [(self.atoms, -3.002)])

    def test_explicit_serial_mode(self):
        order, upstream = {2: None, 1: None}, [(self.atoms, -3.002)]
        serial = self.raw.replace('cpu_workers=8\n', '')
        self.assertEqual(compare(serial, order, upstream, 16000, serial=True),
                         compare(self.raw, order, upstream, 16000))
        for kwargs in ({}, {'serial': False}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                compare(serial, order, upstream, **kwargs)

        lines = serial.splitlines(keepends=True)
        for worker in ('cpu_workers=8', 'cpu_workers=1', 'cpu_workers=', 'cpu_workers=x', ' cpu_workers=8'):
            for at in range(len(lines) + 1):
                raw = ''.join(lines[:at] + [worker + '\n'] + lines[at:])
                with self.subTest(worker=worker, at=at), self.assertRaises(ValueError):
                    compare(raw, order, upstream, serial=True)
        # Parallel mode still needs exactly one well-formed worker line.
        for worker in ('', 'cpu_workers=\n', 'cpu_workers=x\n', 'cpu_workers=8 \n', 'cpu_workers=8\n' * 2):
            with self.subTest(worker=worker), self.assertRaises(ValueError):
                compare(self.raw.replace('cpu_workers=8\n', worker), order, upstream)

        for raw in (''.join(lines[:-1]), serial[:-1], serial + lines[-1], serial + '\n',
                    serial + 'task=0 error=failed\n', serial + lines[1]):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                compare(raw, order, upstream, serial=True)
        with self.assertRaises(ValueError):
            compare(serial, order, upstream, 16008, serial=True)
        for old, new in [('proposals: 16000', 'proposals: 16001'), ('search_calls: 400000', 'search_calls: 1'),
                         ('score_calls: 2', 'score_calls: 1')]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                compare(serial.replace(old, new), order, upstream, serial=True)

    def test_compare_files_serial_mode_and_effort(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ligand = folder/'ligand.pdbqt'
            ligand.write_text(''.join(
                f'ATOM  {i:5d} {name:4s}{"":14s}{x:8.3f}{y:8.3f}{z:8.3f}{"":23s}{kind}\n'
                for i, ((name, kind), (x, y, z)) in reversed(self.atoms.items())))
            ref = folder/'wheel'
            ref.write_text('MODEL 1\nREMARK VINA RESULT: -3.002 0 0\n' + ligand.read_text() + 'ENDMDL\n')
            parallel = self.raw.replace('16000', str(8 * 105 * 112))
            serial = parallel.replace('cpu_workers=8\n', '')
            report = strict_panel.compare_files(serial, folder, ref, serial=True)
            self.assertEqual(report, strict_panel.compare_files(parallel, folder, ref))
            self.assertEqual(report['all_match'], 1)
            wrong_effort = self.raw.replace('cpu_workers=8\n', '')
            for raw, kwargs in [(serial, {}), (parallel, {'serial': True}), (wrong_effort, {'serial': True})]:
                with self.subTest(raw=raw, kwargs=kwargs), self.assertRaises(ValueError):
                    strict_panel.compare_files(raw, folder, ref, **kwargs)

    def test_validate_unpaired_wheel_mode(self):
        with self.assertRaises(ValueError):
            compare(self.raw, {2: None, 1: None}, [(self.atoms, -3.002), (self.atoms, None)])

    def test_fresh_attempt_failure_is_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in strict_panel.INPUTS:
                (folder/name).write_text('fixture')
            ligand = folder/'ligand.pdbqt'
            ligand.write_text(''.join(
                f'ATOM  {i:5d} {name:4s}{"":14s}{x:8.3f}{y:8.3f}{z:8.3f}{"":23s}{kind}\n'
                for i, ((name, kind), (x, y, z)) in reversed(self.atoms.items())))
            ref = folder/'wheel'
            ref.write_text('MODEL 1\nREMARK VINA RESULT: -3.002 0 0\n' + ligand.read_text() + 'ENDMDL\n')
            binary = folder/'binary'
            binary.write_text('fixture')
            hashes = {name: strict_panel.digest(folder/name) for name in strict_panel.INPUTS}
            source = dict(directory=str(folder), inputs=hashes, reference=str(ref),
                          wheel_sha=strict_panel.digest(ref), previous_sha='', previous={'all_match': 1})
            raw = self.raw.replace('16000', str(8 * 105 * 112))
            for failure in ('valid', 'exit', 'stderr', 'truncated', 'budget', 'drift'):
                out = folder/failure

                def run(cmd, stdout, stderr, timeout):
                    output = {'truncated': raw[:-1], 'budget': self.raw}.get(failure, raw)
                    stdout.write(output.encode())
                    stderr.write(b'timing setup_s=1 dock_and_output_s=2\n')
                    if failure == 'stderr':
                        stderr.write(b'task=0 error=failed\n')
                    if failure == 'drift':
                        (folder/'receptor.fdmol').write_text('changed')
                    return SimpleNamespace(returncode=int(failure == 'exit'))

                argv = ['strict_panel', str(ref), str(folder), str(folder), str(out), '--binary', str(binary)]
                with self.subTest(failure=failure), patch.object(sys, 'argv', argv), \
                        patch.object(strict_panel, 'freeze', return_value={'case': source}), \
                        patch.object(strict_panel.subprocess, 'run', run), redirect_stdout(StringIO()):
                    self.assertEqual(strict_panel.main(), 1)
                    record = json.loads((out/'attempts.jsonl').read_text())
                    valid = failure == 'valid'
                    self.assertEqual(record['status'], 'completed' if valid else 'failed', record.get('error'))
                    self.assertEqual('error' in record, not valid)
                    self.assertEqual(json.loads((out/'summary.json').read_text())['completed'], int(valid))
            del hashes['ligand.fdmol']
            with self.assertRaises(ValueError):
                strict_panel.check_inputs(folder, hashes)
