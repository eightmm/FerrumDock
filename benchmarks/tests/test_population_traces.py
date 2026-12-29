import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
import population_traces as pt


class PopulationTraces(unittest.TestCase):
    def test_prefix_validates_bits_work_and_pose_dimensions(self):
        import initial_prefix as probe
        def row(energy=0,n=23,calls=1):
            return f'prefix_reference 1 ({[energy]*6}, [0, {calls}, 0, 2], true, Some({[0]*n}))'
        self.assertEqual(probe.decode(row())[0],1)
        for bad in (row(0x7f800000),row(2**32),row(n=22),row(calls=2)):
            with self.assertRaises(ValueError):
                probe.decode(bad)
        def series(x):
            return 'upload',{i:probe.decode(row(x))[1] for i in range(1,49)}
        first = next(probe.compare(series(0),series(1<<31)))
        self.assertEqual(first['total_base'],first['total_probe'])
        self.assertFalse(first['total_equal'])

    def test_first_record_and_shorter_runs(self):
        a = ('s',['observed 3 0 a','observed 1 4 b'],'z')
        self.assertEqual(pt.first_difference(a,a)[0],'equal')
        self.assertEqual(pt.first_difference(a,('t',[],'z'))[0],'start')
        self.assertEqual(pt.first_difference(a,('s',a[1][:1],'x')),('observation',2,1,4))
        self.assertEqual(pt.first_difference(a,('s',a[1],'x'))[0],'outcome')

    def test_drift_is_nonzero_and_missing_or_wrong_debit_is_rejected(self):
        h = 'a'*64
        lines = []
        for t in ('10gs','1hsg'):
            for c in ('none','elite','novel'):
                for i in range(4):
                    lines.extend([f'trace_begin {t} {c} {i}',f'start_hash {h}'])
                    lines.extend(f'observed {j} 0 Some(0) true evaluations: 2, {h}' for j in range(16))
                    lines.append('hard initialization calls: 2,2')
                    lines.append(f'population {t} carry={c} epoch={i} seed={42+1000*i} work=32 init=32 coords={h}')
        lines.append('test result: ok. 1 passed; 0 failed;')
        text = '\n'.join(lines)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a,b = root/'a',root/'b'
            a.write_text(text)
            b.write_text(text)
            self.assertEqual(pt.compare([a,b],root/'ok'),0)
            b.write_text(text.replace('true','false',1))
            self.assertEqual(pt.compare([a,b],root/'drift'),3)
            for bad in (text.replace('calls: 2,2','calls: 1,2',1),text.split('trace_begin 1hsg')[0]+lines[-1]):
                b.write_text(bad)
                with self.assertRaises(ValueError):
                    pt.parse(b)
