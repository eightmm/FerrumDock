import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
from casf_native import digest, normalize_records, parse_score, protein_heavy
from casf_report import replay
from casf_compare import box_for


TEXT = '''CPU molecular scoring reference — not docking or an established Vina affinity
scoring = vina
evaluation_mode = direct
pose = identity
energy_unit = kcal/mol
reporting_mode = ScoreOnly
score_direction = lower-is-better
intermolecular = -6
intramolecular = 7
intramolecular_reference = 7
constraint_penalty = 0
box_penalty = 0
conformational_divisor = 1.2
vina_effective_torsions = 3.421
reported_score = -5
ligand_xs_sites = 4
receptor_xs_sites = 25
'''


class TestCasfNative(unittest.TestCase):
    def test_replay_rejects_tampered_failed_attempt(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            error = folder/'receptor.stderr'
            error.write_text('missing residue')
            record = dict(code='abcd', scores={}, failures=[dict(stage='receptor')],
                          commands=[dict(stage='receptor',returncode=1,stderr=digest(error))])
            (folder/'result.json').write_text(json.dumps(record))
            self.assertEqual(replay(folder,record,{'binary':'x'},[]),{})
            error.write_text('other')
            with self.assertRaises(ValueError):
                replay(folder,record,{'binary':'x'},[])

    def test_failed_repair_cannot_hide_policy_or_timeout_drift(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            plan = dict(binary='x',repair_carbonyl=True,repair_python='worker',ccd='index')
            flags = ['--repair-carbonyl','--repair-sidechains','--ccd']
            command = dict(stage='receptor',returncode=1,cmd=flags,timeout_s=1350)
            record = dict(code='abcd',scores={},failures=[dict(stage='receptor')],commands=[command])
            def check():
                (folder/'result.json').write_text(json.dumps(record))
                return replay(folder,record,plan,[])
            self.assertEqual(check(),{})
            for patch in (dict(cmd=flags[1:]),dict(cmd=flags[:-1]),dict(timeout_s=180),
                          dict(cmd=flags+['--free-thiol']),dict(cmd=flags+['--casf-protein-mol2','other'])):
                record['commands'] = [{**command,**patch}]
                with self.assertRaises(ValueError):
                    check()

    def test_terminal_model_requires_exact_anchors_and_count(self):
        from casf_native import audit_topology
        t = dict(policy='oxt-anchored-v1',edge=[8172,8186],anchors=[8171,8172,8177],xyz=[15.748,37.284,68.774])
        r = dict(casf_graph=dict(policy='casf-topology-v1',terminal=t,modeled_edges=2),
                 carbonyl=[t],repair=dict(added=[{}],added_edges=[[8,9]]),modeled_heavy_atoms=2)
        audit_topology('1gpk',r)
        with self.assertRaises(ValueError):
            audit_topology('2wer',r)
        with self.assertRaises(ValueError):
            audit_topology('1gpk',dict(r,modeled_heavy_atoms=1))
        t['anchors'][2] += 1
        with self.assertRaises(ValueError):
            audit_topology('1gpk',r)

    def test_topology_replay_requires_observed_and_added_edges(self):
        from casf_report import verify_companion_graph
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            source,graph = path/'heavy.pdb',path/'protein.mol2'
            source.write_text('ATOM      8  CA  SER A   7\nATOM      9  CB  SER A   7\n')
            graph.write_text('@<TRIPOS>ATOM\n1 CA 0 0 0 C.3\n2 CB 0 0 0 C.3\n@<TRIPOS>BOND\n1 1 2 1\n')
            receipt = dict(heavy_serial_map={'8':2,'9':1,'10':4},casf_graph={'heavy_edges':1},
                           repair={'added_edges':[[9,10]]})
            out = path/'receptor.fdmol'
            out.write_text('bond 1 2 single\nbond 1 4 single\nbond 4 5 single\n')
            verify_companion_graph(source,graph,path,receipt)
            for text in ['bond 1 2 single\n','bond 1 4 single\n','bond 1 2 single\nbond 2 4 single\n']:
                out.write_text(text)
                with self.assertRaises(ValueError):
                    verify_companion_graph(source,graph,path,receipt)

    def test_thiol_receipt_and_final_graph_must_agree(self):
        from casf_native import audit_thiol
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'receptor'
            path.mkdir()
            (path.parent/'heavy.pdb').write_text('')
            (path/'receptor.pdbqt').write_text('ATOM      1  CB  CYS A 133 \nATOM      2  SG  CYS A 133 \nATOM      3  HG  CYS A 133 \n')
            graph = 'atom 2 formal_charge=0\nbond 1 2 single\nbond 2 3 single\n'
            receipt = dict(repair=dict(free_thiol=True,added=[dict(residue=['A',133,'','CYS'],atom='SG',serial=9)]),
                           templates={'A:133':'CYS'},modeled_heavy_atoms=1,heavy_serial_map={'9':2})
            output = path/'receptor.fdmol'
            output.write_text(graph)
            audit_thiol(path,receipt)
            for bad in [graph.replace('charge=0','charge=-1'),graph.replace('2 3','2 4'),graph+'bond 2 5 single\n']:
                output.write_text(bad)
                with self.assertRaises(ValueError):
                    audit_thiol(path,receipt)

    def test_upstream_box_is_a_padded_native_envelope(self):
        a = 'ATOM  '.ljust(30)+'  -2.000   0.000   7.000'
        b = 'HETATM'.ljust(30)+'   3.000   1.000   1.000'
        self.assertEqual(box_for(a+'\n'+b),dict(center=[0.5,0.5,4.0],size=[13.,9.,14.]))
        with self.assertRaises(ValueError):
            box_for('END')

    def test_score_only_not_objective(self):
        self.assertEqual(parse_score(TEXT, 'vina')['reported_score'], -5)
        for old,new in [('ScoreOnly','Docking'),('direct','grid'),('CPU','CUDA'),('vina','vinardo'),
                        ('-5','nan'),('reported_score = -5','reported_score = 1'),('box_penalty = 0','box_penalty = 1'),
                        ('reference = 7','reference = 5'),('identity','searched'),('1.2','0')]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                parse_score(TEXT.replace(old,new),'vina')
        with self.assertRaises(ValueError):
            parse_score(TEXT+'reported_score = -5\n','vina')

    def test_record_normalization_preserves_bonds_and_site_identity(self):
        atom = 'ATOM      1  CA  GLY A   1 '
        zinc = 'HETATM    2 ZN    ZN A   1 '.ljust(76)+'ZN'
        header = 'HET    ZN   A   1       1'
        bond = 'CONECT    1    2'
        ss = 'SSBOND   1 CYS A   67    CYS A   94\t 1555'
        text = '\n'.join([header,atom,zinc,bond,ss])+'\n'
        expected = [header.replace('A','Z'),atom,zinc[:21]+'Z'+zinc[22:],bond,ss.expandtabs(8)]
        normalized, edits = normalize_records(text)
        self.assertEqual(normalized.splitlines(),expected)
        self.assertEqual([r['line'] for r in edits],[1,3,5])
        self.assertEqual(normalize_records(normalized),(normalized,[]))
        for extra in ('LINK  ',zinc):
            with self.assertRaises(ValueError):
                normalize_records(text+extra)

    def test_sodium_annotation_is_explicit_and_reversible(self):
        from casf_native import annotate_sodium
        ion = 'HETATM25837 NA    NA A   1       1.000   2.000   3.000  1.00  0.00          NA  '
        text, edits = annotate_sodium(ion+'\n')
        self.assertEqual(text,ion[:78]+'1+\n')
        self.assertEqual(edits,[dict(line=1,before=ion,after=text.rstrip())])
        self.assertEqual(annotate_sodium(text),(text,[]))
        for invalid in (ion[:78]+'2+',ion.replace('NA A','CA A'),ion+'\n'+ion,
                        ion+'\nCONECT25837  123',ion+'\nCONECT  12325837'):
            with self.assertRaises(ValueError):
                annotate_sodium(invalid+'\n')

    def test_keep_heavy_and_metal_connectivity(self):
        def line(i,symbol):
            return f'HETATM{i:5}'.ljust(76)+symbol.rjust(2)
        first,second = line(1,'O'),line(4,'ZN')
        text = '\n'.join([first,line(2,'H'),second,'CONECT    1    2    4','CONECT    2    1','END'])
        self.assertEqual(protein_heavy(text), ('\n'.join([first,second,'CONECT    1    4','END','']),1))
        for extra in ('CONECT    4    6',line(1,'N'),line(5,'D'),line(6,'')):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                protein_heavy(text+'\n'+extra)
