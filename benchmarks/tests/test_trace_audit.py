import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
from trace_audit import first_difference, read


class TraceAuditTest(unittest.TestCase):
    def test_prefix_compares_calls_and_save_after_equal_hunt(self):
        state = [0.,0.,0.,0.,0.,1.,0.,0.,0.]
        events = [('init',state)]+[('trial',state),('hunt',state)]*16
        self.assertNotIn('event',first_difference(events, events))
        changed = events.copy()
        changed[4] = ('hunt',[1.,*state[1:]])
        diff = first_difference(events, changed)
        self.assertEqual((diff['stage'],diff['proposal'],diff['rust_calls']),('hunt',2,1))
        self.assertEqual(first_difference(events,events+[('save',state)])['stage'],'terminal-save-count')
        with self.assertRaises(ValueError):
            first_difference(events[:-2],events)

    def test_serialized_origin_difference_below_pose_threshold(self):
        state = [0.,0.,0.,0.,1.,1.,0.,0.,0.]
        events = [('init',state)]+[('trial',state),('hunt',state)]*16
        changed = events.copy()
        changed[0] = ('init',[*state[:4],1.0000000000000002,*state[5:]])
        self.assertNotIn('event',first_difference(events,changed))
        self.assertEqual(first_difference(events,changed,exact=True)['stage'],'init')

    def test_allow_only_explicit_dock_timing_footer(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'trace'
            trace=''.join(f'{k} 0 0 0 0 0 1 0 0 0 # chain=0\n' for k in ('init','trial','hunt'))
            path.write_text(trace+'timing setup_s=0.1 dock_and_output_s=3.0\n')
            self.assertEqual(len(read(path,False,dock_only=True)[0]),1)
            with self.assertRaises(ValueError):
                read(path,False)
            path.write_text(trace+'unrelated failure\n')
            with self.assertRaises(ValueError):
                read(path,False,dock_only=True)
