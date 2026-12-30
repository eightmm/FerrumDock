from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'empirical_scoring'))
import strict_panel
import strict_traces


class StrictTraceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ligand = self.root/'ligand.pdbqt'
        def atom(i):
            return f'ATOM  {i:5d} C{"":17s}{4:8.3f}{1:8.3f}{3:8.3f}{"":23s}C\n'

        self.ligand.write_text(atom(1) + 'BRANCH 1 2\n' + atom(2) + 'ENDBRANCH 1 2\nTORSDOF 0\n')
        self.log = self.root/'trace'
        self.steps = 105 * 122  # two atoms, one active branch
        self.calls = 2 * self.steps + 2  # one Save, two calls per solve

    def chain(self, calls=None, steps=None):
        pose = ' 0 0 0 0 1 0 0 0 0\n'
        lines = ['init 0' + pose]
        count = 0
        for i in range(16):
            lines.append(f'trial {count}' + pose)
            count += 2
            lines.append(f'hunt {count}' + pose)
            if i == 0:
                count += 2
                lines.append(f'save {count}' + pose)
        lines.append(f'calls {self.calls if calls is None else calls} {self.steps if steps is None else steps}\n')
        return ''.join(lines)

    def check(self, text):
        self.log.write_text(text)
        return strict_traces.cpp_effort(self.log, self.ligand)

    def test_full_schedule_and_individual_totals(self):
        result = self.check(self.chain() * 7 + self.chain(calls=self.calls + 12))
        self.assertEqual(result, dict(steps_per_chain=self.steps, chain_calls=[self.calls] * 7 + [self.calls + 12]))

    def test_reject_offsetting_schedule_or_call_errors(self):
        for pair in (self.chain(steps=self.steps - 1) + self.chain(steps=self.steps + 1),
                     self.chain(calls=self.calls - 1) + self.chain(calls=self.calls + 1)):
            with self.subTest(pair=pair[-32:]), self.assertRaises(ValueError):
                self.check(self.chain() * 6 + pair)

    def test_reject_incomplete_or_impossible_chain(self):
        chain = self.chain()
        for bad in (chain[:-1], chain.split('calls ')[0], chain.replace('trial 4 ', 'trial 5 '),
                    chain.replace('hunt 2 ', 'hunt 1 '),
                    chain.replace('save 4 0 0 0 0 1 0 0 0 0\n', ''),
                    chain.replace('trial 0 0 0 0 0 1 0 0 0 0\n', ''),
                    chain.replace(' 1 0 0 0 0\n', ' 1 0 0 0\n'),
                    self.chain(calls=34 + 2 * 91 * (self.steps - 16) + 1)):
            with self.subTest(bad=bad[-32:]), self.assertRaises(ValueError):
                self.check(chain * 7 + bad)
        with self.assertRaises(ValueError):
            self.check(chain * 7)

    def test_zero_exit_with_short_schedule_fails_runner(self):
        full = self.root/'full'
        full.mkdir()
        ref = self.root/'ref'
        ref.write_text('fixture')
        cpp = self.root/'cpp'
        cpp.write_text('fixture')
        for name in strict_panel.INPUTS - {'ligand.pdbqt'}:
            (self.root/name).write_text('{"center":[0,0,0],"size":[1,1,1]}')
        source = dict(directory=str(self.root), inputs={name: strict_panel.digest(self.root/name)
                                                        for name in strict_panel.INPUTS})
        targets = {}
        with (full/'attempts.jsonl').open('w') as stream:
            for i in range(139):
                target = str(i)
                targets[target] = source
                path = full/f'{target}.stdout'
                path.write_text('fixture')
                print(json.dumps(dict(target=target, status='completed', all_match=1,
                                      sha=strict_panel.digest(path))), file=stream)
        strict_panel.atomic_json(full/'plan.json', dict(binary=strict_panel.digest(ref), flags=strict_panel.FLAGS,
                                                        targets=targets))

        def launch(cmd, stdout, stderr, timeout):
            if cmd[0] == str(ref):
                stdout.write(b'fixture')
            else:
                stderr.write((self.chain() * 7 + self.chain(steps=16)).encode())
            return SimpleNamespace(returncode=0)

        out = self.root/'out'
        argv = ['strict_traces', str(full), str(ref), str(cpp), str(out)]
        with patch.object(sys, 'argv', argv), patch.object(strict_traces.subprocess, 'run', launch), \
                redirect_stdout(StringIO()):
            self.assertEqual(strict_traces.main(), 1)
        records = list(map(json.loads, (out/'attempts.jsonl').read_text().splitlines()))
        self.assertEqual(len(records), 12)
        failed = [r for r in records if 'error' in r]
        self.assertEqual(len(failed), 4)
        for row in failed:
            self.assertEqual((row['arm'], row['returncode']), ('cpp', 0))
            self.assertIn('wrong full schedule', row['error'])
            self.assertEqual(row['stderr_sha'], strict_panel.digest(out / (row['target']+'.cpp.stderr')))
            self.assertNotIn('chain_calls', row)


if __name__ == '__main__':
    unittest.main()
