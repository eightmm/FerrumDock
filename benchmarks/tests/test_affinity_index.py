from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'empirical_scoring'))
import affinity_index


def row(code, measurement):
    return f'{code} NMR 2019 7.25 {measurement} // 1xyz.pdf (synthetic ligand)'


def roster():
    return [f'1{i:03d} NMR 2019 7.25 Ki=1nM 1' for i in range(285)]


class TestAffinityIndex(unittest.TestCase):
    def test_measurement_partition(self):
        measurements = ['Ki=0.25fM', 'Kd=1pM', 'IC50=3uM', 'Ki<2M',
                        'Kd>=4nM', 'IC50<=5mM', 'IC50~6uM', 'Kd~7nM']
        lines = [row(f'2{i:03d}', value) for i, value in enumerate(measurements)]
        result = affinity_index.audit(['  # header', '', *lines], {'1abc'})
        self.assertEqual(result['rows'], 8)
        self.assertEqual(result['exact_Ki'], 1)
        self.assertEqual(result['exact_Kd'], 1)
        self.assertEqual(result['exact_IC50'], 1)
        self.assertEqual(result['IC50'], 3)
        self.assertEqual(result['inequalities'], 3)
        self.assertEqual(result['approximate'], 2)
        self.assertEqual(result['malformed'], 0)
        self.assertEqual(result['eligible_Ki'], 1)
        self.assertEqual(result['eligible_Kd'], 1)

    def test_malformed_rows_never_eligible(self):
        values = ['Ki=0.00nM', 'Kd=-1uM', 'Ki=NaNM', 'Kd=1.2.3M', 'Kd=1',
                  'Ki=1mg', 'Ki=1nM;Kd=2nM', 'IC50=infM', 'Ka=1nM', 'Ki==1pM']
        lines = [row(f'2{i:03d}', value) for i, value in enumerate(values)]
        lines.extend(['broken', row('2xyz', 'Ki=1nM').replace('//', '/'),
                      row('2abc', 'Kd=3pM').replace('7.25', 'NaN'),
                      row('bad!', 'Ki=1nM'), row('2def', 'Ki=1nM')[:-1]])
        result = affinity_index.audit(lines, {'1abc'})
        self.assertEqual(result['malformed'], len(lines))
        self.assertEqual(result['eligible_Ki'] + result['eligible_Kd'], 0)
        self.assertEqual(result['IC50'], 0)

    def test_casf_and_duplicate_exclusions_include_malformed_twins(self):
        lines = [row('1ABC', 'Ki=1nM'), row('1abc', 'Kd=2nM'),
                 row('2xyz', 'Ki=3nM'), '2XYZ broken', row('3abc', 'Kd=4nM'),
                 row('4def', 'Ki=5nM')]
        result = affinity_index.audit(lines, {'1abc', '3abc'})
        self.assertEqual(result['duplicate_ids'], 2)
        self.assertEqual(result['duplicate_rows'], 4)
        self.assertEqual(result['casf_exact_ids_excluded'], 2)
        self.assertEqual(result['casf_rows_excluded'], 3)
        self.assertEqual(result['eligible_Ki'], 1)
        self.assertEqual(result['eligible_Kd'], 0)

    def test_incomplete_or_ambiguous_roster_fails(self):
        lines = roster()
        self.assertEqual(len(affinity_index.casf_ids(lines)), 285)
        for invalid in ([], lines[:-1], lines[:-1] + [lines[0]],
                        lines[:-1] + ['broken'], lines + [row('2abc', 'Ki=1nM')]):
            with self.assertRaises(ValueError):
                affinity_index.casf_ids(invalid)
        for data, excluded in (([], {'1abc'}), (['# only'], {'1abc'}), (lines, set())):
            with self.assertRaises(ValueError):
                affinity_index.audit(data, excluded)

    def test_cli_aggregate_only_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            general = Path(directory) / '2abc'
            casf = Path(directory) / '1xyz'
            casf.write_text('\n'.join(roster()))
            casf_hash = sha256(casf.read_bytes()).hexdigest()
            valid = row('2abc', 'Ki=17.42nM')
            for data, status in ((valid, 0), (valid + '\n2ABC broken', 1)):
                general.write_text(data)
                general_hash = sha256(general.read_bytes()).hexdigest()
                stdout, stderr = StringIO(), StringIO()
                with (patch.object(affinity_index, 'GENERAL_SHA256', general_hash),
                      patch.object(affinity_index, 'CASF_SHA256', casf_hash),
                      redirect_stdout(stdout), redirect_stderr(stderr)):
                    self.assertEqual(affinity_index.main([general, casf]), status)
                self.assertEqual(stderr.getvalue(), '')
                self.assertNotIn('2abc', stdout.getvalue().lower())
                self.assertNotIn('17.42', stdout.getvalue())
                report = json.loads(stdout.getvalue())
                self.assertTrue(all(type(value) is int for value in report.values()))
                self.assertEqual(report['eligible_Ki'], 1 - status)

            with patch.object(affinity_index, 'CASF_SHA256', casf_hash):
                with redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()):
                    self.assertEqual(affinity_index.main([general, casf]), 2)
                    self.assertEqual(output.getvalue(), '')

            for args in ([general], [general, casf], [general, '2abc'], ['2abc', casf]):
                result = subprocess.run([sys.executable, '-B', affinity_index.__file__, *args],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, '')
                self.assertNotIn('2abc', result.stderr)
                self.assertNotIn('17.42', result.stderr)


if __name__ == '__main__':
    unittest.main()
