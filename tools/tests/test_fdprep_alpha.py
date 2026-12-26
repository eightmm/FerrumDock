"""Synthetic planar trans-peptide controls; no structure files required."""
import importlib.util
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdprep_alpha import repair


def step(origin, length, angle):
    return (origin[0]+length*math.cos(math.radians(angle)), origin[1]+length*math.sin(math.radians(angle)))


def fragment():
    ca = (0., 0.)
    n, c = step(ca, 1.458, 180), step(ca, 1.525, 68.8)
    cp = step(n, 1.329, 121.7)
    nn = step(c, 1.329, 5)
    rows = [(1,'CA',step(cp,1.525,185.5)), (1,'C',cp), (1,'O',step(cp,1.231,64)),
            (2,'N',n), (2,'C',c), (2,'O',step(c,1.231,128)),
            (3,'N',nn), (3,'CA',step(nn,1.458,63.3))]
    return [f'ATOM  {i:5} {name:>4} SER A{r:4}    {x:8.3f}{y:8.3f}{0:8.3f}  1.00 20.00          {name[0]:>2}  \n'.encode()
            for i, (r,name,(x,y)) in enumerate(rows, 1)]


@unittest.skipUnless(importlib.util.find_spec('scipy'), 'requires SciPy')
class AlphaTests(unittest.TestCase):
    def test_add_only(self):
        lines = fragment()
        data, additions = repair(b''.join(lines))
        added, = additions
        self.assertLess(math.dist(added['xyz'], (0,0,0)), 0.02)
        after = data.splitlines(True)
        self.assertEqual(after.pop(4)[54:60], b'  0.00')
        self.assertEqual(after, lines)
        self.assertEqual(repair(data), (data, []))

    def test_refuse_breaks_and_short_contacts(self):
        lines = fragment()
        for bad in (lines[:3]+[b'TER\n']+lines[3:], lines[3:],
                    lines + [b'HETATM   12  O   HOH A  99       0.000   0.000   1.000  1.00 20.00           O  \n']):
            with self.assertRaises(ValueError):
                repair(b''.join(bad))
