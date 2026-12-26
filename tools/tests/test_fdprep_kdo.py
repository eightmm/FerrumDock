"""Review-file validation must not manufacture linkages from proximity."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_kdo as kdo
import linked_components


class KdoAssignments(unittest.TestCase):
    def test_review_is_source_bound(self):
        source = b'example'
        doc = dict(policy='reviewed-cys-kdo-v1', basis='review record',
                   source_sha256=hashlib.sha256(source).hexdigest(), sg_c2=[[1, 2]])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'links.json'
            p.write_text(json.dumps(doc))
            r = kdo.assignment(p, source)
            self.assertEqual(r['sha256'], hashlib.sha256(p.read_bytes()).hexdigest())
            with self.assertRaises(ValueError):
                kdo.assignment(p, source + b'x')
            for change in [dict(sg_c2=[]), dict(sg_c2=[[1,1]]), dict(sg_c2=[[1,2],[2,3]]),
                           dict(sg_c2=[[True,2]]), dict(basis=' '), dict(policy='unknown')]:
                p.write_text(json.dumps({**doc, **change}))
                with self.assertRaises(ValueError):
                    kdo.assignment(p, source)

    def test_unresolved_serial_rejected(self):
        with self.assertRaisesRegex(ValueError, 'unlinked'):
            linked_components.assemble(b'END\n', None, kdo={'sg_c2': [[1,2]]})

    def test_no_replacement_of_sulfur_partner(self):
        lines = (b'ATOM      1  SG  CYS A   1\nHETATM    2  C2  KDO A 101\n'
                 b'CONECT    1    4\n')
        with self.assertRaisesRegex(ValueError, 'unlinked'):
            linked_components.assemble(lines, None, kdo={'sg_c2': [[1,2]]})
