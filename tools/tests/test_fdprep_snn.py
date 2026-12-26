"""Synthetic header evidence; no external structure or CCD download."""
import hashlib
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_snn as snn


def link(first, second, length):
    return f'LINK        {first:15}               {second:15}    1555   1555 {length:5.2f}\n'.encode()


class HeaderLinks(unittest.TestCase):
    def setUp(self):
        self.decision = dict(prev_flank={'site': 'ASP X  13 ', 'distance_A': 1.336},
                             snn='SNN X  14 ', gly='GLY X  15 ', imide_link={'distance_A': 1.468})
        self.header = b'HEADER'.ljust(62) + b'0ABC\n'
        self.prev = link(' C   ASP X  13 ', ' N   SNN X  14 ', 1.34)
        self.next = link(' CA  GLY X  15 ', ' N1  SNN X  14 ', 1.47)

    def check(self, data):
        snn.verify_links(data, '0ABC', hashlib.sha256(data).hexdigest(), [self.decision])

    def test_exact_links_in_either_order(self):
        self.check(self.header + self.prev + self.next)
        self.assertEqual(self.decision['polymer_links_source'], 'pinned-LINK-and-geometry')

    def test_ambiguous_and_untrusted(self):
        data = self.header + self.prev + self.next
        for invalid in (data + self.prev, self.header + self.next, data + b'ATOM      1\n',
                        data.replace(b'1.34', b'1.39'), data.replace(b'1555', b'2555'),
                        data.replace(b'0ABC', b'0DEF'), data.replace(b'1.47', b' nan'),
                        data.replace(b'GLY X', b'GLY Y')):
            with self.assertRaises(ValueError):
                self.check(invalid)
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            snn.verify_links(data, '0ABC', '0'*64, [self.decision])

    def test_no_snn_no_change(self):
        raw = b'REMARK SNN\nTER\nEND\n'
        self.assertEqual(snn.assemble(raw, None, None), (raw, {}, []))
