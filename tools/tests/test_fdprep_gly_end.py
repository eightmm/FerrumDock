"""Synthetic tests for tools/fdprep_gly_end.py (no network, GPU or real structures).

An optional live check on the pinned PB2 8F8E files runs only when the
environment variable FDPREP_GLY_END_PB2_DIR points at the ``pb2-308-v1`` tree.
"""

import ast
import contextlib
import hashlib
import importlib.util
import inspect
import io
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:  # the helper needs the pinned chem-venv numpy
    raise unittest.SkipTest("numpy is not installed (use the pinned chem-venv)")

TOOL = Path(__file__).resolve().parents[1] / "fdprep_gly_end.py"
SPEC = importlib.util.spec_from_file_location("fdprep_gly_end", TOOL)
MOD = importlib.util.module_from_spec(SPEC)
sys.modules["fdprep_gly_end"] = MOD
SPEC.loader.exec_module(MOD)

TAIL = ["ALA", "VAL", "SER", "LEU", "ALA", "VAL", "GLY"]   # residues 1..7
LAST = 7


# ----------------------------------------------------------- independent math
def dihedral(a, b, c, d):
    b0, b1, b2 = a - b, c - b, d - c
    b1 = b1 / np.linalg.norm(b1)
    v, w = b0 - np.dot(b0, b1) * b1, b2 - np.dot(b2, b1) * b1
    return math.degrees(math.atan2(np.dot(np.cross(b1, v), w), np.dot(v, w)))


def angle(a, b, c):
    u, v = a - b, c - b
    return math.degrees(math.acos(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v)))


def dist(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def angdiff(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


# ------------------------------------------------------------ synthetic input
def backbone(count, offset):
    """Extended trans backbone; returns [dict(N, CA, C, O)] for ``count`` residues."""
    place = MOD.place
    n = np.array([0.0, 0.0, 0.0])
    ca = np.array([1.458, 0.0, 0.0])
    t = math.radians(180 - 111.2)
    c = ca + 1.525 * np.array([math.cos(t), math.sin(t), 0.0])
    res, phi, psi = [], -120.0, 130.0
    for i in range(count):
        o = place(n, ca, c, 1.231, 120.8, psi + 180.0)
        res.append({"N": n, "CA": ca, "C": c, "O": o})
        nn = place(n, ca, c, 1.329, 116.2, psi)
        nca = place(ca, c, nn, 1.458, 121.7, 180.0)
        nc = place(c, nn, nca, 1.525, 111.2, phi)
        n, ca, c = nn, nca, nc
    return [{k: np.round(v + np.array(offset), 3) for k, v in r.items()} for r in res]


def atom_line(serial, name, res, chain, num, xyz, elem, occ=1.0, alt=" ", charge="", tag="ATOM  "):
    nm = f" {name:<3}" if len(name) < 4 else name
    return (f"{tag:<6}{serial:5d} {nm}{alt}{res:>3} {chain}{num:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{occ:6.2f}{20.0:6.2f}          {elem:>2}{charge:>2}\n")


def header_text(entry="TEST", end=LAST, seq_a=None, seq_b=None, listed_a="C    O", listed_b=None, extra=()):
    seq_a, seq_b = seq_a or TAIL, seq_b or TAIL
    out = [f"HEADER    {'TRANSFERASE':<40}{'01-JAN-20':<9}   {entry:<4}\n"]
    for chain in "AB":
        out.append(f"DBREF  {entry} {chain} {1:4d}  {end:4d} UNP    P1       P1_HUMAN\n")
    for chain, seq in (("A", seq_a), ("B", seq_b)):
        out.append(f"SEQRES {1:3d} {chain} {len(seq):4d}  {' '.join(seq)}\n")
    out += ["REMARK 470\n", "REMARK 470 MISSING ATOM\n", "REMARK 470   M RES CSSEQI  ATOMS\n"]
    if listed_a:
        out.append(f"REMARK 470     GLY A{LAST:4d}    {listed_a}\n")
    if listed_b:
        out.append(f"REMARK 470     GLY B{LAST:4d}    {listed_b}\n")
    out.extend(extra)
    return "".join(out)


class Case:
    """Mutable synthetic two-chain structure; render() returns (source, header, profile)."""

    def __init__(self, b_offset=(40.0, 0.0, 0.0), window=5):
        self.window = window
        self.a = backbone(LAST, (0.0, 0.0, 0.0))
        self.b = backbone(LAST, b_offset)
        self.drop = set()                  # (chain, num, name) removed
        self.extra_a, self.extra_b = [], []    # (name, xyz, elem, kwargs) in terminal residues
        self.tail_lines, self.pre_lines = [], []
        self.header = {}
        self.names_a = list(TAIL)
        self.edit = {}                     # (chain, num, name) -> kwargs for atom_line
        self.shift = {}                    # (chain, num) -> xyz shift
        self.trailer = []

    def source(self):
        lines, serial = list(self.pre_lines), 0
        for chain, res, extra in (("A", self.a, self.extra_a), ("B", self.b, self.extra_b)):
            for i, r in enumerate(res, start=1):
                names = ("N", "CA", "C", "O")
                if chain == "A" and i == LAST:
                    names = ("N", "CA")
                for nm in names:
                    if (chain, i, nm) in self.drop:
                        continue
                    serial += 1
                    xyz = r[nm] + np.array(self.shift.get((chain, i), (0, 0, 0)))
                    nm_name = self.names_a[i - 1] if (chain == "A") else TAIL[i - 1]
                    kw = self.edit.get((chain, i, nm), {})
                    lines.append(atom_line(serial, nm, nm_name, chain, i, xyz, nm[0], **kw))
                if i == LAST:
                    for nm, xyz, elem, kw in extra:
                        serial += 1
                        lines.append(atom_line(serial, nm, "GLY", chain, i, xyz, elem, **kw))
            lines.append("TER\n")
        lines.extend(self.tail_lines)
        lines.append("END\n")
        return "".join(lines)

    def render(self, newline="\n", header_kw=None):
        src = self.source().replace("\n", newline).encode("ascii")
        hdr = header_text(**(header_kw or self.header)).encode("ascii")
        terminal = (MOD.Terminus("A", LAST, "GLY", ("C", "O")), MOD.Terminus("B", LAST, "GLY", ()))
        prof = MOD.Profile("TEST", hashlib.sha256(src).hexdigest(), hashlib.sha256(hdr).hexdigest(),
                           terminal, self.window)
        return src, hdr, prof

    def build(self, **kw):
        src, hdr, prof = self.render()
        return MOD.build_ensemble(src, hdr, prof, **kw)


def parse(data):
    out = []
    for line in data.decode("ascii").splitlines():
        if line[:6] in ("ATOM  ", "HETATM"):
            out.append({"serial": int(line[6:11]), "name": line[12:16].strip(), "chain": line[21],
                        "num": int(line[22:26]), "xyz": np.array([float(line[30:38]), float(line[38:46]),
                                                                  float(line[46:54])]),
                        "occ": float(line[54:60]), "line": line})
    return out


def pick(atoms, chain, num, name):
    (a,) = [x for x in atoms if (x["chain"], x["num"], x["name"]) == (chain, num, name)]
    return a


# ------------------------------------------------------------------ the tests
class BuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = Case()
        cls.src, cls.hdr, cls.prof = cls.case.render()
        cls.ens = MOD.build_ensemble(cls.src, cls.hdr, cls.prof)

    def test_every_grid_cell_is_accounted_for(self):
        ens = self.ens
        self.assertEqual(len(ens.grid), 72)
        self.assertEqual(len({(g["azimuth_deg"], g["plane_deg"]) for g in ens.grid}), 72)
        self.assertEqual(len(ens.branches), sum(g["accepted"] for g in ens.grid))
        self.assertGreater(len(ens.branches), 0)
        for g in ens.grid:
            self.assertEqual(len(g["atoms"]), 3)
            self.assertEqual(g["accepted"], all(a["ok"] for a in g["atoms"]))
            if not g["accepted"]:
                self.assertIn("clearance", g["reason"])
        rec = ens.receipt()
        self.assertEqual(rec["accepted"] + rec["rejected"], 72)
        json.dumps(rec)

    def test_branch_order_is_the_grid_order_not_a_score(self):
        keys = [(b.azimuth_deg, b.plane_deg) for b in self.ens.branches]
        self.assertEqual(keys, sorted(keys))
        params = set(inspect.signature(MOD.build_ensemble).parameters)
        self.assertEqual(params, {"source", "header", "profile", "azimuth_step", "plane_step"})

    def test_observed_lines_preserved_and_only_expected_atoms_added(self):
        src_lines = self.src.splitlines(True)
        old_max = max(a["serial"] for a in parse(self.src))
        for b in self.ens.branches:
            data = self.ens.render(b)
            new = parse(data)
            added = [a for a in new if a["serial"] > old_max]
            self.assertEqual([(a["chain"], a["name"]) for a in added],
                             [("A", "C"), ("A", "O"), ("A", "OXT"), ("B", "OXT")])
            self.assertEqual(sorted(a["serial"] for a in added), list(range(old_max + 1, old_max + 5)))
            self.assertTrue(all(a["occ"] == 0.0 for a in added))
            rest = [x for x in data.splitlines(True) if not (x[:6] == b"ATOM  " and int(x[6:11]) > old_max)]
            self.assertEqual(rest, src_lines)
            lines = data.splitlines(True)
            idx = {int(x[6:11]): i for i, x in enumerate(lines) if x[:6] == b"ATOM  "}
            ca = pick(parse(self.src), "A", LAST, "CA")["serial"]
            ob = pick(parse(self.src), "B", LAST, "O")["serial"]
            self.assertEqual(idx[old_max + 1], idx[ca] + 1)
            self.assertEqual(idx[old_max + 4], idx[ob] + 1)

    def test_geometry_of_every_branch_is_nominal_and_on_the_grid(self):
        for b in self.ens.branches:
            atoms = parse(self.ens.render(b))
            p, n, ca = (pick(atoms, "A", LAST - 1, "C")["xyz"], pick(atoms, "A", LAST, "N")["xyz"],
                        pick(atoms, "A", LAST, "CA")["xyz"])
            c, o, x = (pick(atoms, "A", LAST, k)["xyz"] for k in ("C", "O", "OXT"))
            self.assertAlmostEqual(dist(ca, c), 1.525, delta=0.003)
            self.assertAlmostEqual(dist(c, o), 1.25, delta=0.003)
            self.assertAlmostEqual(dist(c, x), 1.25, delta=0.003)
            self.assertAlmostEqual(angle(n, ca, c), 111.2, delta=0.2)
            self.assertAlmostEqual(angle(ca, c, o), 118.0, delta=0.2)
            self.assertAlmostEqual(angle(o, c, x), 124.0, delta=0.4)
            self.assertLess(angdiff(dihedral(p, n, ca, c), b.azimuth_deg), 0.2)
            self.assertLess(angdiff(dihedral(n, ca, c, o), b.plane_deg), 0.2)
            self.assertLess(angdiff(dihedral(ca, c, o, x), 180.0), 0.5)
            self.assertAlmostEqual(dist(o, x), 2.2, delta=0.06)

    def test_chain_b_planar_oxt_and_cross_chain_independence(self):
        for b in self.ens.branches[:3]:
            atoms = parse(self.ens.render(b))
            ca, c, o, x = (pick(atoms, "B", LAST, k)["xyz"] for k in ("CA", "C", "O", "OXT"))
            self.assertAlmostEqual(dist(c, x), 1.25, delta=0.003)
            self.assertLess(angdiff(dihedral(ca, c, o, x), 180.0), 0.5)
            self.assertAlmostEqual(angle(o, c, x) + angle(ca, c, o) + angle(ca, c, x), 360.0, delta=0.5)
        other = Case(b_offset=(60.0, 5.0, -3.0)).build()   # a different chain B placement
        mine = {b.branch_id: [a.xyz for a in b.added[:3]] for b in self.ens.branches}
        theirs = {b.branch_id: [a.xyz for a in b.added[:3]] for b in other.branches}
        self.assertEqual(mine, theirs)     # nothing is copied or fitted from chain B

    def test_hydrogens_charges_crlf_and_extra_records_are_kept(self):
        case = Case()
        a, b = case.a[LAST - 1], case.b[LAST - 1]
        up = lambda r: r["CA"] + np.array([0.0, 0.0, 1.09])
        case.extra_a = [("H", np.round(a["N"] + np.array([-0.5, 0.9, 0.0]), 3), "H", {}),
                        ("HA2", np.round(up(a) + np.array([0.0, 0.0, 0.0]), 3), "H", {})]
        case.extra_b = [("H", np.round(b["N"] + np.array([-0.5, 0.9, 0.0]), 3), "H", {})]
        case.edit[("A", 3, "N")] = {"charge": "1+"}
        case.pre_lines = ["CRYST1   48.865   88.084   73.562  90.00  97.56  90.00 P 1 21 1      0\n"]
        case.tail_lines = [atom_line(900, "O", "HOH", "W", 1, (80.0, 80.0, 80.0), "O", tag="HETATM"),
                           "CONECT  900\n"]
        src, hdr, prof = case.render("\r\n")
        ens = MOD.build_ensemble(src, hdr, prof)
        self.assertGreater(len(ens.branches), 0)
        out = ens.render(ens.branches[0])
        for line in src.splitlines(True):
            self.assertIn(line, out)
        self.assertIn(b"1+\r\n", out)
        new = [x for x in out.splitlines(True) if x[:6] == b"ATOM  " and int(x[6:11]) > 900]
        self.assertEqual(len(new), 4)
        self.assertTrue(all(x.endswith(b"\r\n") for x in new))
        self.assertEqual(max(a["serial"] for a in parse(src)), 900)
        self.assertEqual(min(int(x[6:11]) for x in new), 901)   # above CONECT/HETATM serials

    def test_clearance_blocks_cells_and_reports_them(self):
        base = self.ens.branches[len(self.ens.branches) // 2]
        o = np.array(base.added[1].xyz)
        case = Case()
        case.tail_lines = [atom_line(500, "O", "HOH", "W", 1, o + np.array([0.3, 0.0, 0.0]), "O", tag="HETATM")]
        ens = case.build()
        ids = {b.branch_id for b in ens.branches}
        self.assertNotIn(base.branch_id, ids)
        rejected = [g for g in ens.grid if not g["accepted"]]
        self.assertGreater(len(rejected), sum(1 for g in self.ens.grid if not g["accepted"]) - 1)
        cell = next(g for g in ens.grid if (g["azimuth_deg"], g["plane_deg"]) == (base.azimuth_deg, base.plane_deg))
        self.assertFalse(cell["accepted"])
        self.assertTrue(any(a["nearest_heavy"]["name"] == "O" and a["nearest_heavy"]["resname"] == "HOH"
                            for a in cell["atoms"] if not a["ok"]))
        self.assertEqual(len(ens.branches) + len(rejected), 72)

    def test_hydrogen_clearance_is_separate_and_closer(self):
        base = self.ens.branches[0]
        c, x = np.array(base.added[0].xyz), np.array(base.added[1].xyz)
        away = (x - c) / np.linalg.norm(x - c)   # outward from C, so only O is close
        # a water hydrogen 2.2 A from O passes (> 2.0), 1.7 A fails
        far, near = Case(), Case()
        far.tail_lines = [atom_line(500, "H1", "HOH", "W", 1, x + 2.2 * away, "H", tag="HETATM")]
        near.tail_lines = [atom_line(500, "H1", "HOH", "W", 1, x + 1.7 * away, "H", tag="HETATM")]
        self.assertIn(base.branch_id, {b.branch_id for b in far.build().branches})
        self.assertNotIn(base.branch_id, {b.branch_id for b in near.build().branches})

    def test_all_blocked_raises_instead_of_silently_returning_nothing(self):
        case = Case()
        a = case.a[LAST - 1]
        prev = case.a[LAST - 2]["C"]
        waters = []
        for i, az in enumerate(range(0, 360, 30)):
            c = np.round(MOD.place(prev, a["N"], a["CA"], 1.525, 111.2, az), 3)
            waters.append(atom_line(500 + i, "O", "HOH", "W", i + 1, c, "O", tag="HETATM"))
        case.tail_lines = waters
        with self.assertRaisesRegex(MOD.GlyEndError, "no feasible"):
            case.build()

    def test_blocked_chain_b_oxt_raises(self):
        x = self.ens.fixed[0]["xyz"]
        case = Case()
        case.tail_lines = [atom_line(500, "O", "HOH", "W", 1, np.array(x) + 0.5, "O", tag="HETATM")]
        with self.assertRaisesRegex(MOD.GlyEndError, "B7: planar OXT is blocked"):
            case.build()

    def test_step_arguments_are_validated_and_finer_grid_is_complete(self):
        with self.assertRaises(MOD.GlyEndError):
            self.case.build(azimuth_step=7)
        with self.assertRaises(MOD.GlyEndError):
            self.case.build(plane_step=45 + 1)
        ens = self.case.build(azimuth_step=60, plane_step=90)
        self.assertEqual(len(ens.grid), 6 * 2)


class IdentityTests(unittest.TestCase):
    def fail(self, case, pattern, **kw):
        with self.assertRaisesRegex(MOD.GlyEndError, pattern):
            case.build(**kw)

    def test_source_and_header_pins(self):
        src, hdr, prof = Case().render()
        with self.assertRaisesRegex(MOD.GlyEndError, "source SHA-256"):
            MOD.build_ensemble(src + b"\n", hdr, prof)
        with self.assertRaisesRegex(MOD.GlyEndError, "header SHA-256"):
            MOD.build_ensemble(src, hdr + b"REMARK 1\n", prof)

    def test_header_entry_dbref_seqres_remark470_and_links(self):
        c = Case()
        c.header = dict(entry="XXXX")
        self.fail(c, "HEADER entry id")
        c = Case()
        c.header = dict(end=LAST + 1)
        self.fail(c, "DBREF does not end")
        c = Case()
        c.header = dict(seq_a=TAIL[:-1] + ["ALA"])
        self.fail(c, "SEQRES last residue")
        c = Case()
        c.header = dict(seq_b=TAIL[:-3] + ["PRO"] + TAIL[-2:])
        self.fail(c, "observed tail")
        c = Case()
        c.header = dict(listed_a=None)
        self.fail(c, "REMARK 470 lists \\[\\]")
        c = Case()
        c.header = dict(listed_a="C")
        self.fail(c, "REMARK 470 lists")
        c = Case()
        c.header = dict(listed_b="O")
        self.fail(c, "REMARK 470 lists")
        link = "LINK         OXT GLY A   7                 ZN    ZN A 101     1555   1555  1.99\n"
        c = Case()
        c.header = dict(extra=[link])
        self.fail(c, "LINK")
        c = Case()
        c.header = dict(extra=["MODRES TEST GLY A    7  XXX  MODIFIED\n"])
        self.fail(c, "MODRES")

    def test_multi_model_and_short_seqres_are_refused(self):
        c = Case()
        c.pre_lines = ["MODEL        1\n"]
        self.fail(c, "multi-model")
        Case(window=6).build()          # SEQRES has 7 residues: window 6 is the longest allowed
        c = Case(window=7)
        self.fail(c, "SEQRES missing or too short")


class SourceEvidenceTests(unittest.TestCase):
    def fail(self, case, pattern):
        with self.assertRaisesRegex(MOD.GlyEndError, pattern):
            case.build()

    def test_numbering_gap_inside_window(self):
        c = Case()
        for nm in ("N", "CA", "C", "O"):
            c.drop.add(("A", 4, nm))
        self.fail(c, "gap")

    def test_stretched_peptide_is_not_bridged(self):
        c = Case()
        c.shift[("A", LAST)] = (1.0, 0.0, 0.0)
        self.fail(c, "peptide C-N")

    def test_altloc_partial_occupancy_and_element(self):
        c = Case()
        c.edit[("A", LAST, "N")] = {"alt": "A"}
        self.fail(c, "alternate")
        c = Case()
        c.edit[("A", LAST - 1, "C")] = {"occ": 0.5}
        self.fail(c, "occupancy")
        src, hdr, prof = Case().render()
        lines = src.decode().splitlines(True)
        lines[1] = lines[1][:76] + "  \n"
        bad = "".join(lines).encode()
        prof = MOD.Profile("TEST", hashlib.sha256(bad).hexdigest(), prof.header_sha256, prof.termini, 5)
        with self.assertRaisesRegex(MOD.GlyEndError, "element column"):
            MOD.build_ensemble(bad, hdr, prof)

    def test_existing_terminal_atoms_or_conflicting_hydrogens(self):
        c = Case()
        c.extra_a = [("OXT", c.a[LAST - 1]["CA"] + 1.3, "O", {})]
        self.fail(c, "heavy atoms")
        c = Case()
        c.extra_a = [("HXT", c.a[LAST - 1]["CA"] + np.array([5.0, 5, 5]), "H", {})]
        self.fail(c, "hydrogen HXT")
        c = Case()
        n = c.a[LAST - 1]["N"]
        c.extra_a = [("H", np.round(n + np.array([0, 1.0, 0]), 3), "H", {}),
                     ("H2", np.round(n + np.array([0, 0, 1.0]), 3), "H", {})]
        self.fail(c, "more than one hydrogen on N")

    def test_chain_b_must_match_the_header(self):
        c = Case()
        c.drop.add(("B", LAST, "O"))
        self.fail(c, "heavy atoms")

    def test_polymer_after_terminus_and_conect_on_residue(self):
        c = Case()
        c.tail_lines = [atom_line(500, "N", "ALA", "A", LAST + 1, (9, 9, 9), "N")]
        self.fail(c, "polymer atom follows")
        c = Case()
        n_serial = LAST * 4 - 4 + 1       # serial of A7 N (6 full residues of 4 atoms, then N)
        c.tail_lines = [f"CONECT{n_serial:5d}{1:5d}\n"]
        self.fail(c, "CONECT references")

    def test_ter_alone_does_not_confirm_a_terminus(self):
        c = Case()
        c.header = dict(end=LAST + 3)
        with self.assertRaisesRegex(MOD.GlyEndError, "DBREF does not end"):
            c.build()


class InterfaceTests(unittest.TestCase):
    def test_native_terminal_graph_rejects_swapped_names_charge_and_lost_peptide(self):
        rows, bonds, meta, parents, mapping = [], {}, {}, {}, {}
        for chain, start in [('A', 1), ('B', 8)]:
            for offset, name in enumerate(('C', 'N', 'CA', 'C', 'O', 'OXT', 'H')):
                serial = start + offset
                site = ('GLY', 1390) if offset else ('VAL', 1389)
                row = atom_line(serial, name, site[0], chain, site[1], (serial, 0., 0.), name[0])
                rows.append(row.rstrip()[:76].ljust(77) + ('HD' if name == 'H' else name[0]))
                mapping[serial] = serial
                meta[serial] = (-1 if name == 'OXT' else 0, 0)
            parents[start + 6] = start + 1
            for i, j in ((0,1), (1,2), (2,3), (3,4), (3,5), (1,6)):
                bonds[start+i, start+j] = ('double' if j == 4 else 'single', False)
        text = '\n'.join(rows)
        def check():
            MOD.validate(text.encode(), text, mapping, bonds, meta, parents, {'added': []})
        check()
        mapping[5], mapping[6] = 6, 5
        with self.assertRaisesRegex(MOD.GlyEndError, 'atom name'):
            check()
        mapping[5], mapping[6] = 5, 6
        meta[6] = (0, 0)
        with self.assertRaisesRegex(MOD.GlyEndError, 'formal charge'):
            check()
        meta[6] = (-1, 0)
        del bonds[8, 9]
        with self.assertRaisesRegex(MOD.GlyEndError, 'peptide'):
            check()

    def test_imports_are_stdlib_plus_numpy(self):
        tree = ast.parse(TOOL.read_text())
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                mods.add(node.module.split(".")[0])
        self.assertLessEqual(mods - {"numpy"} - {"__future__"}, set(sys.stdlib_module_names))
        self.assertIn("numpy", mods)

    def test_nerf_conventions(self):
        a, b, c = np.array([1.0, 0, 0]), np.array([0.0, 0, 0]), np.array([0.0, 0, 1.0])
        for t in (-150, -60, 0, 45, 90, 170):
            d = MOD.place(a, b, c, 1.5, 110.0, t)
            self.assertAlmostEqual(dist(c, d), 1.5, places=9)
            self.assertAlmostEqual(angle(b, c, d), 110.0, places=6)
            self.assertLess(angdiff(dihedral(a, b, c, d), t), 1e-6)
            self.assertLess(angdiff(MOD.dihedral(a, b, c, d), t), 1e-6)

    def test_cli_writes_all_branches_and_refuses_overwrite(self):
        case = Case()
        src, hdr, prof = case.render()
        MOD.PROFILES["TEST"] = prof
        self.addCleanup(MOD.PROFILES.pop, "TEST", None)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "s.pdb").write_bytes(src)
            (tmp / "h.pdb").write_bytes(hdr)
            args = ["--source", str(tmp / "s.pdb"), "--header", str(tmp / "h.pdb"), "--out-dir",
                    str(tmp / "out"), "--profile", "TEST"]
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(MOD.main(args), 0)
            receipt = json.loads((tmp / "out" / "s-gly-end-receipt.json").read_text())
            pdbs = sorted((tmp / "out").glob("*.pdb"))
            self.assertEqual(len(pdbs), receipt["accepted"])
            self.assertEqual(len(receipt["grid"]), 72)
            self.assertIn("rejected", out.getvalue())
            for rec in receipt["branches"]:
                data = (tmp / "out" / f"s-gly-end-{rec['id']}.pdb").read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), rec["sha256"])
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(MOD.main(args), 2)
            self.assertIn("refusing to overwrite", err.getvalue())
            (tmp / "bad.pdb").write_bytes(src + b"\n")
            bad = args[:1] + [str(tmp / "bad.pdb")] + args[2:4] + ["--out-dir", str(tmp / "out2")] + args[6:]
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(MOD.main(bad), 2)
            self.assertFalse((tmp / "out2").exists())


PB2 = os.environ.get("FDPREP_GLY_END_PB2_DIR")


@unittest.skipUnless(PB2 and (Path(PB2) / "source/inputs/8F8E_XJI/8F8E_XJI_protein.pdb").exists(),
                     "set FDPREP_GLY_END_PB2_DIR to the pb2-308-v1 tree for the live 8F8E check")
class Live8F8ETests(unittest.TestCase):
    def test_pinned_8f8e(self):
        root = Path(PB2)
        src = (root / "source/inputs/8F8E_XJI/8F8E_XJI_protein.pdb").read_bytes()
        hdr = (root / "research09/8F8E.pdb").read_bytes()
        ens = MOD.build_ensemble(src, hdr)
        self.assertEqual((len(ens.grid), len(ens.branches)), (72, 56))
        old_max = max(a["serial"] for a in parse(src))
        added = [a for a in parse(ens.render(ens.branches[0])) if a["serial"] > old_max]
        self.assertEqual([(a["chain"], a["name"], a["serial"] - old_max) for a in added],
                         [("A", "C", 1), ("A", "O", 2), ("A", "OXT", 3), ("B", "OXT", 4)])
        self.assertEqual(old_max, 4633)
        self.assertEqual(ens.fixed[0]["xyz"], [-2.405, -18.237, -16.981])
        self.assertEqual(ens.receipt()["rejected"], 16)
        header = root / 'research09/8F8E.pdb'
        branch = ens.branches[0]
        working, rec = MOD.prepare_branch(src, src, (header, branch.branch_id))
        self.assertEqual(working, ens.render(branch))
        self.assertEqual(rec['branch'], branch.branch_id)
        view = MOD.template_view(working)
        self.assertEqual(sorted(view.splitlines()), sorted(working.splitlines()))
        for chain in ('A', 'B'):
            names = [l[12:16].strip() for l in view.decode().splitlines() if l[17:27] == f'GLY {chain}1390 ']
            self.assertLess(names.index('OXT'), names.index('O'))
        with self.assertRaisesRegex(MOD.GlyEndError, 'unknown or rejected'):
            MOD.prepare_branch(src, src, (header, 'az999-pl999'))
        with self.assertRaises(MOD.GlyEndError):
            MOD.build_ensemble(src, hdr + b" ", MOD.PROFILE_8F8E)


if __name__ == "__main__":
    unittest.main()
