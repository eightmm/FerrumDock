import hashlib
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import fdprep_casf_graph as graph


class CompanionGraph(unittest.TestCase):
    def test_source_pair_is_pinned_and_explicit_edges_never_removed(self):
        pdb = (b'ATOM      4  OE1 GLU A  70       1.000   0.000   0.000  1.00  0.00           O  \n'
               b'ATOM      5  NH1 ARG A  73       2.600   0.000   0.000  1.00  0.00           N  \n')
        mol = (b'@<TRIPOS>ATOM\n1 OE1 1 0 0 O.2\n2 NH1 2.6 0 0 N.pl3\n@<TRIPOS>BOND\n')
        with self.assertRaises(ValueError):
            graph.prepare(pdb,mol)
        def check(src,companion):
            spec = (hashlib.sha256(companion).hexdigest(),('A:70','A:73'),('OE1','NH1'))
            with patch.dict(graph.PAIRS,{hashlib.sha256(src).hexdigest():spec}):
                return graph.prepare(src,companion)
        self.assertEqual(check(pdb,mol)[0],set())
        for src,companion in [(pdb,mol+b'1 1 2 1\n'),(pdb+b'CONECT    4    5\n',mol),
                              (pdb,mol.replace(b'2.6',b'2.7'))]:
            with self.assertRaises(ValueError):
                check(src,companion)

    def test_exact_connectivity_after_serial_permutation(self):
        sources = {(1,2),(1,3)}
        serials = {1:8,2:4,3:3}
        graph.validate(sources,serials,{(4,8),(3,8),(8,9)})
        for bad in [{(4,8)},{(4,8),(3,8),(3,4)}]:
            with self.assertRaises(ValueError):
                graph.validate(sources,serials,bad)
        with self.assertRaises(ValueError):
            graph.validate(sources,{1:8,2:4,3:4},{(4,8)})
