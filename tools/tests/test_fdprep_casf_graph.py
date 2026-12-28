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

    def test_sidechain_edges_never_replace_observed_edges(self):
        src = (b'ATOM      1  CA  SER A   7\nATOM      2  CB  SER A   7\n'
               b'ATOM      3  N   VAL A   8\n')
        model = src + b'ATOM      4  OG  SER A   7\n'
        def check(edges, working=model):
            return graph.extend_model(src,working,{(1,2)},dict(added=[dict(serial=4)],added_edges=edges))
        self.assertEqual(check([[2,4]]),{(1,2),(2,4)})
        for edges in [[],[[1,2]],[[2,4],[2,4]],[[3,4]],[[2,5]]]:
            with self.assertRaises(ValueError):
                check(edges)
        with self.assertRaises(ValueError):
            check([[2,4]],model.replace(b' CB ',b' XX '))

    def test_disulfide_and_conect_are_both_evidence(self):
        lines = ['SSBOND   1 CYS A   34    CYS A   55', 'ATOM    486  SG  CYS A  34',
                 'ATOM    704  SG  CYS A  55','CONECT  486  485']
        self.assertEqual(graph.explicit_edges(lines),{(486,704),(485,486)})
        with self.assertRaises(ValueError):
            graph.explicit_edges(lines[:2])

    def test_exact_connectivity_after_serial_permutation(self):
        sources = {(1,2),(1,3)}
        serials = {1:8,2:4,3:3}
        graph.validate(sources,serials,{(4,8),(3,8),(8,9)})
        for bad in [{(4,8)},{(4,8),(3,8),(3,4)}]:
            with self.assertRaises(ValueError):
                graph.validate(sources,serials,bad)
        with self.assertRaises(ValueError):
            graph.validate(sources,{1:8,2:4,3:4},{(4,8)})
