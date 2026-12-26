"""Synthetic tests for tools/fdprep_carbonyl.py."""

import importlib.util
import json
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "fdprep_carbonyl", Path(__file__).resolve().parents[1] / "fdprep_carbonyl.py")
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)

# Residue 1 ALA then residue 2 GLY, planar trans peptide.
BASE = [
    ("N", "ALA", 1, (0.000, 0.000, 0.000), "N"),
    ("CA", "ALA", 1, (1.458, 0.000, 0.000), "C"),
    ("C", "ALA", 1, (2.009, 1.420, 0.000), "C"),
    ("O", "ALA", 1, (1.251, 2.390, 0.000), "O"),
    ("CB", "ALA", 1, (1.986, -0.760, -1.200), "C"),
    ("N", "GLY", 2, (3.332, 1.540, 0.000), "N"),
    ("CA", "GLY", 2, (3.970, 2.850, 0.000), "C"),
    ("C", "GLY", 2, (5.480, 2.700, 0.000), "C"),
    ("O", "GLY", 2, (6.000, 1.600, 0.000), "O"),
]
HOH = ("HETATM  900  O   HOH A 900       1.300   2.300   0.500"
       "  1.00 20.00           O\n")


def pdb(rows=BASE, drop=(), ter=False, extra=()):
    out = []
    for idx, (n, r, num, xyz, el) in enumerate(rows, start=1):
        if idx - 1 not in drop:
            nm = f" {n:<3}" if len(n) < 4 else n
            out.append(f"ATOM  {idx:5d} {nm} {r:>3} A{num:4d}    "
                       f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}"
                       f"  1.00 20.00          {el:>2}\n")
        if ter and idx == 5:
            out.append("TER\n")
    out.extend(extra)
    return "".join(out).encode()


class CarbonylTest(unittest.TestCase):
    def setUp(self):
        self.src = pdb(drop=(3,))

    def fails(self, data):
        with self.assertRaises(ValueError):
            MOD.repair_missing_oxygen(data)

    def test_inserts_after_c_and_preserves(self):
        out, add = MOD.repair_missing_oxygen(self.src)
        old, new = self.src.decode().splitlines(True), out.decode().splitlines(True)
        self.assertEqual(new[:3] + new[4:], old)
        self.assertEqual(add[0]["serial"], 10)
        self.assertEqual(int(new[3][6:11]), 10)
        self.assertEqual(new[3][12:16], " O  ")
        self.assertEqual(new[3][54:66], '  0.00  0.00')
        self.assertEqual(new[3][76:78], ' O')
        json.dumps(add)
        x, y, z = (float(new[3][k:k + 8]) for k in (30, 38, 46))
        self.assertAlmostEqual(z, 0.0, 3)
        self.assertAlmostEqual(((x - 2.009) ** 2 + (y - 1.42) ** 2) ** .5, 1.231, 2)
        self.assertGreater(y, 1.9)

    def test_missing_anchor_element_is_not_guessed(self):
        self.fails(self.src.replace(b'           C\n', b'            \n'))

    def test_nothing_missing(self):
        d = pdb()
        self.assertEqual(MOD.repair_missing_oxygen(d), (d, []))

    def test_two_missing(self):
        self.fails(pdb(drop=(3, 8)))

    def test_terminal_missing(self):
        self.fails(pdb(drop=(8,)))

    def test_ter_between(self):
        self.fails(pdb(drop=(3,), ter=True))

    def test_oxt_present(self):
        rows = list(BASE)
        rows[3] = ("OXT",) + rows[3][1:]
        self.fails(pdb(rows))

    def test_missing_side_chain_atom(self):
        self.fails(pdb(drop=(3, 4)))

    def test_gap_in_numbering(self):
        rows = [r if r[2] == 1 else (r[0], r[1], 3, r[3], r[4]) for r in BASE]
        self.fails(pdb(rows, drop=(3,)))

    def test_far_next_nitrogen(self):
        rows = list(BASE)
        n, r, num, (x, y, z), el = rows[5]
        rows[5] = (n, r, num, (x + 2.0, y, z), el)
        self.fails(pdb(rows, drop=(3,)))

    def test_cis_rejected(self):
        rows = list(BASE)
        n, r, num, _, el = rows[6]
        rows[6] = (n, r, num, (3.100, 0.700, 0.000), el)
        self.fails(pdb(rows, drop=(3,)))

    def test_collision(self):
        self.fails(pdb(drop=(3,), extra=[HOH]))

    def test_zero_occupancy_untrusted(self):
        s = self.src.decode().replace("  1.00 20.00", "  0.00 20.00", 2)
        self.fails(s.encode())

    def test_hydrogen_is_not_observed_heavy(self):
        lines = self.src.decode().splitlines(True)
        lines[2] = lines[2][:76] + " H" + lines[2][78:]
        self.fails("".join(lines).encode())

    def test_altloc_rejected(self):
        lines = self.src.decode().splitlines(True)
        lines[2] = lines[2][:16] + "A" + lines[2][17:]
        self.fails("".join(lines).encode())

    def test_serial_above_max(self):
        extra = ["HETATM  500 ZN    ZN B 500      50.000  50.000  50.000"
                 "  1.00 20.00          ZN\n"]
        _, add = MOD.repair_missing_oxygen(pdb(drop=(3,), extra=extra))
        self.assertEqual(add[0]["serial"], 501)

    def test_multi_model_rejected(self):
        two = (b"MODEL 1\n" + self.src + b"ENDMDL\nMODEL 2\n" + self.src
               + b"ENDMDL\n")
        self.fails(two)

    def test_nonascii_rejected(self):
        self.fails(self.src + "é".encode())


if __name__ == "__main__":
    unittest.main()
