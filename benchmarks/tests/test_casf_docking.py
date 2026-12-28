import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
from casf_docking import METHODS, labels, molecule, ranking, score_rows, summarize


BLOCK = '''demo_12
2 1 1 0 0
SMALL
@<TRIPOS>ATOM
1 CA 1.1 2 3 C.2
2 O 2 3 4 O.2
@<TRIPOS>BOND
1 1 2 2
@<TRIPOS>SUBSTRUCTURE
'''


class DockingPower(unittest.TestCase):
    def test_graph_checks_do_not_depend_on_display_name(self):
        name,graph,xyz = molecule(BLOCK)
        self.assertEqual((name,xyz[0]),('demo_12',(1.1,2.,3.)))
        self.assertEqual(graph,molecule(BLOCK.replace('CA','C'))[1])
        self.assertNotEqual(graph,molecule(BLOCK.replace('C.2','C.3'))[1])
        self.assertNotEqual(graph,molecule(BLOCK.replace('1 1 2 2','1 1 2 1'))[1])
        for invalid in (BLOCK.replace('1.1','nan'),BLOCK.replace('2 O','1 O'),
                        BLOCK.replace('1 1 2 2','1 1 3 2'),BLOCK.replace('2 1 1 0 0','3 1 1 0 0')):
            with self.assertRaises(ValueError):
                molecule(invalid)

    def test_labels_require_full_ids_without_duplicates(self):
        text = '#code rmsd\na_1 2.00\na_ligand 0\n'
        self.assertEqual(labels(text,['a_1','a_ligand'],'a_ligand')['a_1'],2.)
        for invalid in (text+'a_1 0\n',text.replace('2.00','inf'),text.replace('a_1','a_2'),
                        text.replace('ligand 0','ligand 0.1')):
            with self.assertRaises(ValueError):
                labels(invalid,['a_1','a_ligand'],'a_ligand')

    def test_screen_repeat_and_partial_class_accounting(self):
        from casf_screen_pilot import report
        text = '0 -4 3 -2 1 -8\n1 -4 3 -2 1 -8\n2 -3 0 -1 0 -1\n'
        scores = score_rows(text,['one','two'],None)
        self.assertEqual(scores['g1'],{'one':-8,'two':-1})
        with self.assertRaisesRegex(ValueError,'screen repeat drift'):
            score_rows(text.replace('-8','-9',1),['one','two'],None)
        rows = [dict(code=c,status='scored',stage='complete',best={k:v[c] for k,v in scores.items()})
                for c in ('one','two')]
        rows.append(dict(code='three',status='failed',stage='identity'))
        summary = report(rows,{'one','three'})
        self.assertEqual((summary['total'],summary['scored'],summary['binders'],summary['scored_binders']),
                         (3,2,2,1))
        self.assertEqual(summary['available_only']['g1']['roc_auc'],1)
        self.assertEqual(report(rows,{'three'})['reason'],'missing class')
        with self.assertRaisesRegex(ValueError,'duplicate ligand'):
            report(rows+rows,{'one'})

    def test_control_is_never_ranked_and_intra_is_separate(self):
        text = '0 -10 0 -11 0 -20\n1 -4 3 -2 1 -8\n2 -3 0 -1 0 -1\n'
        scores = score_rows(text,['native','pose'],[-10,0,-11,0])
        self.assertEqual(scores['vina_inter'],{'native':-4,'pose':-3})
        self.assertEqual(scores['vina_total'],{'native':-1,'pose':-3})
        self.assertEqual(scores['g1'],{'native':-8,'pose':-1})
        for invalid in (text.replace('-10','-9'),text.replace('2 -3','1 -3'),text.replace('-8','nan'),text+'\n'):
            with self.assertRaises(ValueError):
                score_rows(invalid,['native','pose'],[-10,0,-11,0])

    def test_ties_do_not_use_truth_and_failures_stay_in_denominator(self):
        record = ranking({'b':-1,'a':-1},{'b':2.0,'a':5.})
        self.assertEqual(record,dict(first_hit=2,top_rmsd=5.,top_tied=True))
        miss = ranking({'a':-1},{'a':2.01})
        self.assertIsNone(miss['first_hit'])
        report = summarize([dict(status='completed',target=1,count=2,with_native=dict.fromkeys(METHODS,record),
                                 decoys_only=dict.fromkeys(METHODS,miss)),dict(stage='identity',status='failed')])
        self.assertEqual((report['planned'],report['completed']),(2,1))
        self.assertEqual(report['with_native']['g1']['hits']['1'],0)
        self.assertEqual(report['with_native']['g1']['hits']['2'],1)
        self.assertEqual(report['decoys_only']['g1']['covered'],0)
        self.assertIsNone(report['g1_top1_minus']['decoys_only']['vina_inter']['ci95_pp'])
