"""Opt-in terminal-GLY C/O/OXT hypothesis ensemble for fixed-column PDB text.

Experimental and independent of ``fdprep_cli``.  The helper does NOT promote
any receptor to primary eligibility; it only turns a header-confirmed,
unblocked C-terminal glycine with missing carbonyl atoms into an explicit
ensemble of geometric hypotheses.  Nothing is chosen by score, RMSD or by
copying another chain's atoms.

Scope of the pinned 8F8E profile (PB2 8F8E_XJI):

* chain A GLY1390: REMARK 470 lists C and O as missing; add C, O and OXT on a
  fixed torsion grid (azimuth about N-CA, carboxylate plane about CA-C);
* chain B GLY1390: C and O observed; add OXT by planar completion only.

Evidence required before anything is modeled (every item fails closed):

* SHA-256 pins of the source and the header text, and the header entry id;
* header DBREF end == residue number and SEQRES last residue == residue name
  for the chain, and the SEQRES tail equals the observed residue names;
* REMARK 470 for the residue equals exactly the atoms the source lacks;
* no LINK/MODRES involving the residue, no CONECT on its atoms, no MODEL,
  altloc, partial occupancy, later polymer residue, numbering gap or stretched
  peptide bond in the checked window (no gap bridging, no inferred terminus
  from TER);
* observed anchor geometry in range, and every added atom clear of every other
  atom (heavy and hydrogen) after coordinate rounding.

Every grid cell is reported, accepted or rejected, with the reason.  Observed
lines (heavy atoms, hydrogens, serials, charge columns, CONECT order) are
kept byte-for-byte and in order; added ATOM lines are inserted after the
residue's last observed line with fresh serials and occupancy 0.00.  The
protonation state of the new carboxylate is NOT decided here.  Constants are
nominal library values and are not fitted to any reference.

Dependencies: Python standard library and numpy only.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

RULE = "hypothetical-gly-end-v1"
CA_C = 1.525          # A: CA-C length (A)
N_CA_C = 111.2        # A: N-CA-C angle (deg)
C_O = 1.25            # carboxylate C-O length (A)
CA_C_O = 118.0        # A: CA-C-O angle (deg); gives O-C-OXT = 124 deg
HEAVY_CLEARANCE = 2.5   # new heavy atom vs other heavy atom, strict (A)
H_CLEARANCE = 2.0       # any pair involving a hydrogen, strict (A)
ADDED_OCCUPANCY = 0.0
ADDED_BFACTOR = 0.0
PEPTIDE_CN = (1.25, 1.42)
N_CA = (1.40, 1.53)
BOND_BOUNDS = {"CA-C": (1.45, 1.60), "C-O": (1.15, 1.35)}
ANGLE_BOUNDS = {"CNCA": (105.0, 135.0), "NCAC": (100.0, 125.0), "CAC=O": (110.0, 130.0)}
OXT_O_OXT = (2.05, 2.35)
ROUND = 3
MAX_SERIAL = 99999


class GlyEndError(ValueError):
    """The evidence is insufficient or contradictory; nothing was modeled."""


@dataclasses.dataclass(frozen=True)
class Terminus:
    chain: str
    resseq: int
    resname: str = "GLY"
    missing: tuple = ()          # atoms listed by REMARK 470 and absent in source


@dataclasses.dataclass(frozen=True)
class Profile:
    entry: str
    source_sha256: str
    header_sha256: str
    termini: tuple
    window: int = 5              # previous residues that must be observed/contiguous


PROFILE_8F8E = Profile(
    entry="8F8E",
    source_sha256="8a29bf689ddaf4365940c6df7ffbb8063e94c2bd95b91e4b3364263df45dc225",
    header_sha256="9d2872a80298f2c7e0b9318d1ffb8fb052b380d6435bacbd0f47c7ecf24bf6b4",
    termini=(Terminus("A", 1390, "GLY", ("C", "O")), Terminus("B", 1390, "GLY", ())),
)
PROFILES = {"8F8E": PROFILE_8F8E}


# ----------------------------------------------------------------- geometry
def _unit(v):
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        raise GlyEndError("degenerate geometry")
    return v / n


def angle(a, b, c):
    u, v = _unit(a - b), _unit(c - b)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(u, v))))))


def dihedral(a, b, c, d):
    """IUPAC torsion a-b-c-d in degrees (looking b->c, clockwise positive)."""
    b1, b2, b3 = b - a, c - b, d - c
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    return math.degrees(math.atan2(float(np.dot(np.cross(n1, n2), _unit(b2))),
                                   float(np.dot(n1, n2))))


def place(a, b, c, length, angle_deg, torsion_deg):
    """Atom d bonded to c with angle b-c-d and torsion a-b-c-d (NeRF)."""
    bc = _unit(c - b)
    n = _unit(np.cross(b - a, bc))
    m = np.cross(n, bc)
    th, tt = math.radians(angle_deg), math.radians(torsion_deg)
    return c + length * (-math.cos(th) * bc
                         + math.sin(th) * (math.cos(tt) * m + math.sin(tt) * n))


def _round(x):
    return np.round(np.asarray(x, dtype=float), ROUND)


# ------------------------------------------------------------------ parsing
@dataclasses.dataclass(frozen=True)
class Atom:
    index: int
    record: str
    serial: int
    name: str
    altloc: str
    resname: str
    chain: str
    resseq: int
    icode: str
    xyz: tuple
    occupancy: float
    element: str

    @property
    def residue(self):
        return (self.chain, self.resseq, self.icode.strip())

    @property
    def is_h(self):
        return self.element in ("H", "D")

    @property
    def vec(self):
        return np.array(self.xyz)


def _text_lines(data, what):
    if not isinstance(data, (bytes, bytearray)):
        raise GlyEndError(f"{what} must be bytes")
    lines = bytes(data).splitlines(True)
    try:
        return [x.decode("ascii") for x in lines], lines
    except UnicodeDecodeError as exc:
        raise GlyEndError(f"{what} is not ASCII: {exc}") from None


def _int(text, what, lineno):
    try:
        return int(text)
    except ValueError:
        raise GlyEndError(f"line {lineno}: bad {what} {text!r}") from None


def parse_atoms(source):
    """Return (atoms, conect_serials, raw_lines) for fixed-column PDB text."""
    text, raw = _text_lines(source, "source")
    atoms, conect = [], set()
    for i, line in enumerate(text):
        tag = line[:6]
        if tag.strip() in ("MODEL", "ENDMDL"):
            raise GlyEndError("multi-model source is unsupported")
        if tag == "CONECT":
            body = line.rstrip("\r\n")[6:]
            for k in range(0, len(body), 5):
                if body[k:k + 5].strip():
                    conect.add(_int(body[k:k + 5], "CONECT serial", i + 1))
        if tag not in ("ATOM  ", "HETATM"):
            continue
        body = line.rstrip("\r\n")
        if len(body) < 54:
            raise GlyEndError(f"line {i + 1}: truncated coordinate record")
        try:
            xyz = tuple(float(body[k:k + 8]) for k in (30, 38, 46))
            occ = float(body[54:60])
        except ValueError:
            raise GlyEndError(f"line {i + 1}: unreadable coordinates/occupancy") from None
        element = body[76:78].strip().upper() if len(body) >= 78 else ""
        if not element:
            raise GlyEndError(f"line {i + 1}: element column is blank (fail closed)")
        atoms.append(Atom(i, tag.strip(), _int(body[6:11], "serial", i + 1), body[12:16].strip(),
                          body[16], body[17:20].strip(), body[21], _int(body[22:26], "resseq", i + 1),
                          body[26], xyz, occ, element))
    serials = [a.serial for a in atoms]
    if len(set(serials)) != len(serials):
        raise GlyEndError("duplicate atom serials in source")
    return atoms, conect, raw


def _header_records(header):
    text, _ = _text_lines(header, "header")
    return [x.rstrip("\r\n").ljust(80) for x in text]


def _res_names_by_chain(lines):
    seq = {}
    for line in lines:
        if line[:6] != "SEQRES":
            continue
        chain = line[11]
        ser, num = _int(line[7:10], "SEQRES serial", 0), _int(line[13:17], "SEQRES count", 0)
        d = seq.setdefault(chain, {"num": num, "serials": [], "res": []})
        if d["num"] != num:
            raise GlyEndError(f"SEQRES chain {chain}: inconsistent residue count")
        d["serials"].append(ser)
        d["res"].extend(line[19:].split())
    for chain, d in seq.items():
        if d["serials"] != list(range(1, len(d["serials"]) + 1)):
            raise GlyEndError(f"SEQRES chain {chain}: serials are not 1..n")
        if len(d["res"]) != d["num"]:
            raise GlyEndError(f"SEQRES chain {chain}: {len(d['res'])} residues, declared {d['num']}")
    return seq


def _remark470(lines):
    rows, active = {}, False
    pat = re.compile(r"^REMARK 470\s+([A-Z0-9]{3})\s+(\S)\s*(-?\d+)([A-Za-z]?)\s+(.+)$")
    for line in lines:
        if not line.startswith("REMARK 470"):
            continue
        if "M RES CSSEQI" in line:
            active = True
            continue
        if not active or not line[10:].strip():
            continue
        m = pat.match(line)
        if not m:
            raise GlyEndError(f"unparsable REMARK 470 row (multi-model?): {line!r}")
        key = (m.group(2), int(m.group(3)), m.group(4).strip())
        rows.setdefault(key, []).append((m.group(1), m.group(5).split()))
    return rows


def verify_header(header, profile):
    """Check the pinned header against every terminus; return per-site evidence."""
    if hashlib.sha256(header).hexdigest() != profile.header_sha256:
        raise GlyEndError("header SHA-256 does not match the pinned profile")
    lines = _header_records(header)
    head = [x for x in lines if x.startswith("HEADER")]
    if len(head) != 1 or head[0][62:66].strip().upper() != profile.entry:
        raise GlyEndError(f"HEADER entry id is not {profile.entry}")
    if any(x.startswith("MODEL") for x in lines):
        raise GlyEndError("header declares multiple models")
    seqres = _res_names_by_chain(lines)
    missing = _remark470(lines)
    evidence = {}
    for t in profile.termini:
        site = f"{t.chain}{t.resseq}"
        db = [x for x in lines if x.startswith("DBREF ") and x[7:11] == profile.entry
              and x[12] == t.chain]
        if not db:
            raise GlyEndError(f"{site}: no DBREF for chain")
        ends = [(_int(x[20:24], "DBREF end", 0), x[24]) for x in db]
        if max(e for e, _ in ends) != t.resseq or any(c.strip() for e, c in ends if e == t.resseq):
            raise GlyEndError(f"{site}: DBREF does not end at the residue (or has an insertion code)")
        seq = seqres.get(t.chain)
        if not seq or len(seq["res"]) < profile.window + 1:
            raise GlyEndError(f"{site}: SEQRES missing or too short")
        if seq["res"][-1] != t.resname:
            raise GlyEndError(f"{site}: SEQRES last residue is {seq['res'][-1]}, not {t.resname}")
        for x in lines:
            if x[:6] == "MODRES" and x[16] == t.chain and x[18:22].strip() == str(t.resseq):
                raise GlyEndError(f"{site}: MODRES touches the residue")
            if x[:4] == "LINK":
                for ch, num in ((x[21], x[22:26].strip()), (x[51], x[52:56].strip())):
                    if ch == t.chain and num == str(t.resseq):
                        raise GlyEndError(f"{site}: LINK record involves the residue")
        listed = missing.get((t.chain, t.resseq, ""), [])
        names = sorted(a for _, atoms in listed for a in atoms)
        if len(listed) > 1 or (listed and listed[0][0] != t.resname):
            raise GlyEndError(f"{site}: REMARK 470 rows are inconsistent")
        if names != sorted(t.missing):
            raise GlyEndError(f"{site}: REMARK 470 lists {names}, profile expects {sorted(t.missing)}")
        evidence[(t.chain, t.resseq)] = {
            "dbref": [x.strip() for x in db], "seqres_tail": seq["res"][-(profile.window + 1):],
            "seqres_count": seq["num"], "remark470_missing": names,
        }
    return evidence


# -------------------------------------------------------- site verification
def _site(atoms, conect, t, profile, seq_tail):
    residues = {}
    for a in atoms:
        residues.setdefault(a.residue, []).append(a)
    site = f"{t.chain}{t.resseq}"
    res = residues.get((t.chain, t.resseq, ""))
    if not res or any(a.record != "ATOM" or a.resname != t.resname for a in res):
        raise GlyEndError(f"{site}: residue absent or not an ATOM {t.resname}")
    if [a.index for a in res] != list(range(res[0].index, res[0].index + len(res))):
        raise GlyEndError(f"{site}: residue atoms are not contiguous in the file")
    if any(a.serial in conect for a in res):
        raise GlyEndError(f"{site}: CONECT references residue atoms (link not allowed)")
    if any(a.altloc.strip() for a in res):
        raise GlyEndError(f"{site}: alternate locations present")
    for a in atoms:  # nothing polymeric may follow in this chain
        if a.chain == t.chain and a.record == "ATOM" and (
                a.resseq > t.resseq or (a.resseq == t.resseq and a.icode.strip())
                or (a.residue != res[0].residue and a.index > res[-1].index)):
            raise GlyEndError(f"{site}: polymer atom follows the terminus ({a.name} {a.resseq})")
    window = [residues.get((t.chain, t.resseq - k, "")) for k in range(profile.window, 0, -1)]
    if any(w is None for w in window):
        raise GlyEndError(f"{site}: residue gap inside the {profile.window}-residue window")
    names = [w[0].resname for w in window] + [t.resname]
    if names != seq_tail:
        raise GlyEndError(f"{site}: observed tail {names} != SEQRES tail {seq_tail}")
    chain_res = window + [res]
    for r in chain_res:
        if any(a.record != "ATOM" or a.altloc.strip() for a in r):
            raise GlyEndError(f"{site}: window residue has HETATM/altloc atoms")

    def get(r, name):
        got = [a for a in r if a.name == name and not a.is_h]
        if len(got) != 1 or got[0].occupancy != 1.0:
            raise GlyEndError(f"{site}: {r[0].resname}{r[0].resseq} {name} missing, duplicated or occupancy != 1")
        return got[0]
    for before, after in zip(chain_res, chain_res[1:]):  # peptide continuity
        d = float(np.linalg.norm(get(before, "C").vec - get(after, "N").vec))
        if not PEPTIDE_CN[0] < d < PEPTIDE_CN[1]:
            raise GlyEndError(f"{site}: peptide C-N {d:.3f} A outside {PEPTIDE_CN} (gap/link)")
    heavy = sorted(a.name for a in res if not a.is_h)
    expect = sorted({"N", "CA"} | ({"C", "O"} if not t.missing else set()))
    if heavy != expect:
        raise GlyEndError(f"{site}: heavy atoms {heavy} != expected {expect} (terminal alias/extra atoms)")
    n, ca = get(res, "N"), get(res, "CA")
    hs = [a for a in res if a.is_h]
    for h in hs:  # hydrogens must belong to N/CA; none may imply an existing carboxyl
        if min(np.linalg.norm(h.vec - n.vec), np.linalg.norm(h.vec - ca.vec)) > 1.3:
            raise GlyEndError(f"{site}: hydrogen {h.name} is not on N/CA (terminal state conflict)")
    if sum(1 for h in hs if np.linalg.norm(h.vec - n.vec) <= 1.3) > 1:
        raise GlyEndError(f"{site}: more than one hydrogen on N (not a peptide N)")
    prev = get(window[-1], "C")
    out = {"residue": res, "n": n, "ca": ca, "prev_c": prev, "hydrogens_on_ca":
           [h for h in hs if np.linalg.norm(h.vec - ca.vec) <= 1.3]}
    dn = float(np.linalg.norm(n.vec - ca.vec))
    if not N_CA[0] < dn < N_CA[1] or not ANGLE_BOUNDS["CNCA"][0] < angle(
            prev.vec, n.vec, ca.vec) < ANGLE_BOUNDS["CNCA"][1]:
        raise GlyEndError(f"{site}: N-CA length/C-N-CA angle outside tolerance")
    if t.missing:
        return out
    c, o = get(res, "C"), get(res, "O")
    checks = [("CA-C", float(np.linalg.norm(c.vec - ca.vec))), ("C-O", float(np.linalg.norm(o.vec - c.vec)))]
    for key, v in checks:
        if not BOND_BOUNDS[key][0] < v < BOND_BOUNDS[key][1]:
            raise GlyEndError(f"{site}: {key} {v:.3f} A outside {BOND_BOUNDS[key]}")
    for key, v in (("NCAC", angle(n.vec, ca.vec, c.vec)), ("CAC=O", angle(ca.vec, c.vec, o.vec))):
        if not ANGLE_BOUNDS[key][0] < v < ANGLE_BOUNDS[key][1]:
            raise GlyEndError(f"{site}: {key} {v:.1f} deg outside {ANGLE_BOUNDS[key]}")
    out.update(c=c, o=o)
    return out


# ---------------------------------------------------------------- clearance
class _Environment:
    """All source atoms except the target residue, plus its own non-bonded atoms."""

    def __init__(self, atoms, site):
        self.atoms = atoms
        self.residue = site["residue"][0].residue

    def nearest(self, xyz, exclude_names, extra=()):
        """Return (heavy_nearest, h_nearest) as (distance, descriptor|None)."""
        best = {False: (math.inf, None), True: (math.inf, None)}
        for a in self.atoms:
            if a.residue == self.residue and a.name in exclude_names:
                continue
            d = float(np.linalg.norm(a.vec - xyz))
            if d < best[a.is_h][0]:
                best[a.is_h] = (d, a)
        for name, v, is_h in extra:
            d = float(np.linalg.norm(v - xyz))
            if d < best[is_h][0]:
                best[is_h] = (d, name)
        return best[False], best[True]


def _desc(x):
    if x is None:
        return None
    if isinstance(x, str):
        return x
    return {"serial": x.serial, "name": x.name, "resname": x.resname, "chain": x.chain, "resseq": x.resseq}


def _check(env, items):
    """items: [(name, xyz, exclude_names, extra)]. Return (ok, report)."""
    report, ok = [], True
    for name, xyz, exclude, extra in items:
        (dh, ah), (dd, ad) = env.nearest(xyz, exclude, extra)
        good = dh > HEAVY_CLEARANCE and dd > H_CLEARANCE
        ok &= good
        report.append({"name": name, "ok": good, "nearest_heavy_A": round(dh, 3) if dh < math.inf else None,
                       "nearest_heavy": _desc(ah), "nearest_h_A": round(dd, 3) if dd < math.inf else None,
                       "nearest_h": _desc(ad)})
    return ok, report


# ----------------------------------------------------------------- ensemble
@dataclasses.dataclass(frozen=True)
class Added:
    chain: str
    resseq: int
    name: str
    serial: int
    xyz: tuple
    anchor_index: int           # 0-based source line after which the row is inserted


@dataclasses.dataclass(frozen=True)
class Branch:
    branch_id: str
    azimuth_deg: int
    plane_deg: int
    added: tuple


@dataclasses.dataclass
class Ensemble:
    source: bytes
    profile: Profile
    evidence: dict
    branches: list
    grid: list
    fixed: list                # additions identical in every branch (planar OXT sites)
    bonds: list
    parameters: dict
    lines: list

    def render(self, branch):
        rows = {}
        for a in branch.added:
            rows.setdefault(a.anchor_index, []).append(_row(self.lines[a.anchor_index], a))
        return b"".join(line + b"".join(rows.get(i, [])) for i, line in enumerate(self.lines))

    def receipt(self):
        return {
            "tool": "fdprep_gly_end", "rule": RULE, "status": "experimental opt-in hypothesis ensemble; "
            "not primary eligibility; no scoring or reference used for selection",
            "entry": self.profile.entry, "source_sha256": hashlib.sha256(self.source).hexdigest(),
            "header_sha256": self.profile.header_sha256, "parameters": self.parameters,
            "evidence": {f"{c}{n}": v for (c, n), v in self.evidence.items()},
            "intended_new_bonds": self.bonds,
            "grid": self.grid, "accepted": len(self.branches),
            "rejected": sum(1 for g in self.grid if not g["accepted"]),
            "fixed_additions": self.fixed,
            "branches": [{"id": b.branch_id, "azimuth_deg": b.azimuth_deg, "plane_deg": b.plane_deg,
                          "sha256": hashlib.sha256(self.render(b)).hexdigest(),
                          "added": [dataclasses.asdict(a) | {"occupancy": ADDED_OCCUPANCY}
                                    for a in b.added]} for b in self.branches],
        }


def _row(anchor, a):
    ending = anchor[len(anchor.rstrip(b"\r\n")):]
    t = anchor.rstrip(b"\r\n").decode("ascii").ljust(80)
    name = f" {a.name:<3}" if len(a.name) < 4 else a.name
    x, y, z = a.xyz
    row = (f"{t[:6]}{a.serial:5d} {name}{t[16:30]}{x:8.3f}{y:8.3f}{z:8.3f}"
           f"{ADDED_OCCUPANCY:6.2f}{ADDED_BFACTOR:6.2f}{t[66:76]}{a.name[0]:>2}  ")
    return row.encode("ascii") + (ending or b"\n")


def _strip_check(source_lines, rendered, serials):
    kept = [x for x in rendered.splitlines(True)
            if not (x[:6] == b"ATOM  " and int(x[6:11]) in serials)]
    if b"".join(kept) != b"".join(source_lines):
        raise GlyEndError("internal: observed lines were not preserved byte-for-byte")


def _divides(step, whole, what):
    if not isinstance(step, int) or step <= 0 or whole % step:
        raise GlyEndError(f"{what} step must be a positive integer divisor of {whole}")


def build_ensemble(source, header, profile=PROFILE_8F8E, *, azimuth_step=30, plane_step=30):
    """Return an Ensemble of every feasible hypothesis; raises GlyEndError otherwise."""
    _divides(azimuth_step, 360, "azimuth")
    _divides(plane_step, 180, "plane")
    if hashlib.sha256(source).hexdigest() != profile.source_sha256:
        raise GlyEndError("source SHA-256 does not match the pinned profile")
    header_evidence = verify_header(header, profile)
    atoms, conect, lines = parse_atoms(source)
    full = [t for t in profile.termini if t.missing]
    if any(t.resname != "GLY" or t.missing not in ((), ("C", "O")) for t in profile.termini):
        raise GlyEndError("only GLY with missing C+O or complete C/O is supported")
    if len(full) > 1 or not profile.termini:
        raise GlyEndError("exactly zero or one missing-C/O terminus is supported (grid explosion)")
    sites = {}
    for t in profile.termini:
        sites[(t.chain, t.resseq)] = _site(atoms, conect, t, profile,
                                           header_evidence[(t.chain, t.resseq)]["seqres_tail"])
    next_serial = max([a.serial for a in atoms] + sorted(conect) + [0]) + 1
    if next_serial + 4 > MAX_SERIAL:
        raise GlyEndError("no free fixed-column serials")
    serials, nxt = {}, next_serial
    for t in profile.termini:
        for name in (("C", "O", "OXT") if t.missing else ("OXT",)):
            serials[(t.chain, t.resseq, name)] = nxt
            nxt += 1

    envs = {k: _Environment(atoms, s) for k, s in sites.items()}

    fixed, fixed_items, bonds = [], [], []
    for t in profile.termini:
        if t.missing:
            continue
        s = sites[(t.chain, t.resseq)]
        c, o, ca = s["c"].vec, s["o"].vec, s["ca"].vec
        oxt = _round(c - C_O * _unit(_unit(o - c) + _unit(ca - c)))
        d_oo = float(np.linalg.norm(o - oxt))
        if not OXT_O_OXT[0] < d_oo < OXT_O_OXT[1]:
            raise GlyEndError(f"{t.chain}{t.resseq}: planar OXT O...OXT {d_oo:.3f} A out of range")
        ok, rep = _check(envs[(t.chain, t.resseq)], [("OXT", oxt, {"C", "CA", "O"}, ())])
        if not ok:
            raise GlyEndError(f"{t.chain}{t.resseq}: planar OXT is blocked: {rep[0]}")
        fixed_items.append(Added(t.chain, t.resseq, "OXT", serials[(t.chain, t.resseq, "OXT")],
                                 tuple(float(v) for v in oxt), sites[(t.chain, t.resseq)]["residue"][-1].index))
        fixed.append({"chain": t.chain, "resseq": t.resseq, "name": "OXT", "serial": fixed_items[-1].serial,
                      "xyz": list(fixed_items[-1].xyz), "clearance": rep[0], "construction": "planar completion"})
        bonds.append([t.chain, t.resseq, "C", "OXT"])

    grid, branches = [], []
    for t in full:
        s = sites[(t.chain, t.resseq)]
        env = envs[(t.chain, t.resseq)]
        prev_c, n, ca = s["prev_c"].vec, s["n"].vec, s["ca"].vec
        anchor = s["residue"][-1].index
        ca_h = {h.name for h in s["hydrogens_on_ca"]}
        fx = [(f"{f.chain}{f.resseq} OXT (planar)", np.array(f.xyz), False) for f in fixed_items]
        bonds += [[t.chain, t.resseq, "CA", "C"], [t.chain, t.resseq, "C", "O"], [t.chain, t.resseq, "C", "OXT"]]
        for az in range(0, 360, azimuth_step):
            c = _round(place(prev_c, n, ca, CA_C, N_CA_C, az))
            for pl in range(0, 180, plane_step):
                o = _round(place(n, ca, c, C_O, CA_C_O, pl))
                ox = _round(place(n, ca, c, C_O, CA_C_O, pl + 180.0))
                cell = {"azimuth_deg": az, "plane_deg": pl, "chain": t.chain}
                # Names excluded are the new atom's own 1-2/1-3 partners; O...OXT is 1-3.
                items = [("C", c, {"CA", "N"} | ca_h, fx), ("O", o, {"C", "CA"}, fx),
                         ("OXT", ox, {"C", "CA"}, fx)]
                ok, rep = _check(env, items)
                cell["atoms"] = rep
                cell["accepted"] = bool(ok)
                if not ok:
                    cell["reason"] = "clearance: " + ", ".join(r["name"] for r in rep if not r["ok"])
                grid.append(cell)
                if not ok:
                    continue
                added = [Added(t.chain, t.resseq, nm, serials[(t.chain, t.resseq, nm)],
                               tuple(float(v) for v in xyz), anchor)
                         for nm, xyz in (("C", c), ("O", o), ("OXT", ox))]
                branch = Branch(f"az{az:03d}-pl{pl:03d}", az, pl, tuple(added))
                _verify_branch(branch, n, ca, prev_c, az, pl)
                branches.append(branch)
    if full and not branches:
        raise GlyEndError("no feasible C/O/OXT branch (every grid cell is blocked); see rejected grid")
    # fixed planar OXT atoms ride along in every branch
    out = []
    for b in branches:
        out.append(dataclasses.replace(b, added=b.added + tuple(fixed_items)))
    if not full:
        out = [Branch("fixed", 0, 0, tuple(fixed_items))]
    # assign file order (serials ascend with profile order; rows are inserted after anchors)
    ens = Ensemble(bytes(source), profile, header_evidence, out, grid, fixed, bonds,
                   {"azimuth_step_deg": azimuth_step, "plane_step_deg": plane_step, "ca_c_A": CA_C,
                    "n_ca_c_deg": N_CA_C, "c_o_A": C_O, "ca_c_o_deg": CA_C_O,
                    "heavy_clearance_A": HEAVY_CLEARANCE, "h_clearance_A": H_CLEARANCE,
                    "added_occupancy": ADDED_OCCUPANCY, "window": profile.window, "rounding": ROUND,
                    "selection": "none: all feasible branches retained",
                    "protonation": "not decided; downstream preparation owns the carboxylate state"}, lines)
    new_serials = set(serials.values())
    for b in ens.branches:
        data = ens.render(b)
        _strip_check(lines, data, new_serials)
        if len({a.serial for a in b.added}) != len(b.added):
            raise GlyEndError("internal: duplicate added serials")
    return ens


def _verify_branch(branch, n, ca, prev_c, az, plane):
    c, o, ox = (np.array(a.xyz) for a in branch.added)
    tol = 0.005
    pairs = [(np.linalg.norm(c - ca), CA_C), (np.linalg.norm(o - c), C_O), (np.linalg.norm(ox - c), C_O)]
    if any(abs(a - b) > tol for a, b in pairs):
        raise GlyEndError("internal: built bond length deviates from the nominal value")
    if abs(angle(n, ca, c) - N_CA_C) > 0.3 or abs(angle(ca, c, o) - CA_C_O) > 0.3 \
            or abs(angle(ca, c, ox) - CA_C_O) > 0.3:
        raise GlyEndError("internal: built angle deviates from the nominal value")
    if abs(((dihedral(prev_c, n, ca, c) - az + 180) % 360) - 180) > 0.3:
        raise GlyEndError("internal: azimuth torsion deviates")
    if abs(((dihedral(n, ca, c, o) - plane + 180) % 360) - 180) > 0.3:
        raise GlyEndError("internal: plane torsion deviates")
    if abs(dihedral(ca, c, o, ox)) > 0.5 and abs(abs(dihedral(ca, c, o, ox)) - 180) > 0.5:
        raise GlyEndError("internal: carboxylate is not planar")


def prepare_branch(source, selected, request):
    """Insert only the chosen branch's new records into the selected view."""
    header, branch_id = request
    with Path(header).open('rb') as stream:
        ensemble = build_ensemble(source, stream.read(2_000_001))
    branch = next((b for b in ensemble.branches if b.branch_id == branch_id), None)
    if branch is None:
        raise GlyEndError('unknown or rejected terminal glycine branch')
    inserts = {}
    for a in branch.added:
        anchor = ensemble.lines[a.anchor_index]
        inserts.setdefault(anchor, []).append(_row(anchor, a))
    result = []
    for line in selected.splitlines(True):
        result.append(line)
        result.extend(inserts.pop(line, ()))
    if inserts:
        raise GlyEndError('selected receptor lost a terminal glycine anchor')
    record = dict(rule=RULE, branch=branch_id, header_sha256=ensemble.profile.header_sha256,
                  source_sha256=ensemble.profile.source_sha256, parameters=ensemble.parameters,
                  added=[dataclasses.asdict(a) for a in branch.added], accepted=len(ensemble.branches),
                  tested=len(ensemble.grid), state='CGLY, OXT -1; explicit experimental branch')
    return b''.join(result), record


def template_view(data):
    # Meeko CGLY maps the first of the two carboxylate oxygens to OXT.
    lines = data.splitlines(True)
    for chain in 'AB':
        site = f'GLY {chain}1390 '.encode()
        by_name = {l[12:16].strip(): i for i, l in enumerate(lines)
                   if l.startswith(b'ATOM  ') and l[17:27] == site}
        if not {b'O', b'OXT'} <= by_name.keys():
            raise GlyEndError('missing terminal oxygen')
        i, j = by_name[b'O'], by_name[b'OXT']
        if i < j:
            lines[i], lines[j] = lines[j], lines[i]
    return b''.join(lines)


def validate(working, text, serial_map, bonds, metadata, parents, record):
    written = {int(l[6:11]): l for l in text.splitlines() if l.startswith(('ATOM  ', 'HETATM'))}
    for chain in 'AB':
        site = f'GLY {chain}1390 '
        members = [s for s, l in written.items() if l[17:27] == site]
        ids = {written[s][12:16].strip(): s for s in members}
        if (len(members) != 6 or set(ids) != {'N','CA','C','O','OXT','H'}
                or parents.get(ids['H']) != ids['N'] or written[ids['H']][77:].strip() != 'HD'):
            raise GlyEndError('CGLY export identity or polar H mismatch')
        if any(metadata[s] != (-1 if name == 'OXT' else 0, 0) for name, s in ids.items()):
            raise GlyEndError('CGLY export formal charge mismatch')
        for line in working.decode('ascii').splitlines():
            if line.startswith('ATOM  ') and line[17:27] == site:
                s = serial_map[int(line[6:11])]
                if ids.get(line[12:16].strip()) != s or line[30:54] != written[s][30:54]:
                    raise GlyEndError('CGLY atom name or coordinate mismatch')
        prev = [s for s, l in written.items() if l[17:27] == f'VAL {chain}1389 ' and l[12:16].strip() == 'C']
        if len(prev) != 1:
            raise GlyEndError('ambiguous preceding VAL carbonyl')
        actual = {pair: value for pair, value in bonds.items() if set(pair).intersection(members)}
        ids['prev'] = prev[0]
        expected = {tuple(sorted((ids[a], ids[b]))): ('double' if b == 'O' else 'single', False)
                    for a, b in [('prev','N'),('N','H'),('N','CA'),('CA','C'),('C','O'),('C','OXT')]}
        if actual != expected:
            raise GlyEndError('CGLY exported bond or peptide mismatch')
        for atom in record['added']:
            if atom['chain'] != chain:
                continue
            for line in written.values():
                if line[17:27] == site:
                    continue
                point = tuple(float(line[i:i+8]) for i in (30, 38, 46))
                cutoff = H_CLEARANCE if line[77:].strip() in ('HD', 'H') else HEAVY_CLEARANCE
                if math.dist(atom['xyz'], point) <= cutoff:
                    raise GlyEndError('CGLY contact after receptor preparation')


# ---------------------------------------------------------------------- CLI
def write_ensemble(ens, out_dir, stem="gly-end"):
    """Write one PDB per branch plus receipt JSON; never overwrite; all-or-nothing names."""
    out = Path(out_dir)
    names = {b.branch_id: out / f"{stem}-{b.branch_id}.pdb" for b in ens.branches}
    receipt = out / f"{stem}-receipt.json"
    clash = [p for p in [*names.values(), receipt] if p.exists()]
    if clash:
        raise GlyEndError(f"refusing to overwrite: {clash[0]}")
    out.mkdir(parents=True, exist_ok=True)
    for b in ens.branches:
        with open(names[b.branch_id], "xb") as fh:
            fh.write(ens.render(b))
    with open(receipt, "x", encoding="utf-8") as fh:
        json.dump(ens.receipt(), fh, indent=1, sort_keys=True)
        fh.write("\n")
    return [*names.values(), receipt]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--header", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--profile", default="8F8E", choices=sorted(PROFILES))
    ap.add_argument("--azimuth-step", type=int, default=30)
    ap.add_argument("--plane-step", type=int, default=30)
    args = ap.parse_args(argv)
    try:
        ens = build_ensemble(args.source.read_bytes(), args.header.read_bytes(), PROFILES[args.profile],
                             azimuth_step=args.azimuth_step, plane_step=args.plane_step)
        paths = write_ensemble(ens, args.out_dir, args.source.stem + "-gly-end")
    except (GlyEndError, OSError) as exc:
        print(f"fdprep_gly_end: refused: {exc}", file=sys.stderr)
        return 2
    print(f"{len(ens.branches)} branches accepted of {len(ens.grid)} grid cells "
          f"({len(ens.grid) - len(ens.branches)} rejected, all listed in the receipt); wrote {len(paths)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
