"""Independent stdlib encoding of the WS28-A v1 golden inputs."""

import hashlib
import struct
import unittest
from pathlib import Path

VECTORS = Path(__file__).resolve().parents[2] / "fixtures/result_identity/v1.tsv"
FRAME = "수용체/α"


def text(value):
    utf8 = value.encode("utf-8")
    return struct.pack("<Q", len(utf8)) + utf8


def digest(domain, *fields):
    return hashlib.sha256(text("ferrumdock/result-identity/v1/" + domain) + b"".join(fields)).hexdigest()


def u64s(*values):
    return struct.pack("<" + "Q" * len(values), *values)


def f64s(*values):
    return struct.pack("<" + "d" * len(values), *values)


def optional(value, encode):
    return b"\x00" if value is None else b"\x01" + encode(value)


def atom(element, ad_type, xs_type, formal, partial, isotope=None, parent=None):
    return b"".join((
        text(element), text(ad_type), optional(xs_type, text),
        optional(formal, lambda charge: struct.pack("<b", charge)), f64s(partial),
        optional(isotope, lambda mass: struct.pack("<H", mass)), optional(parent, u64s),
    ))


def topology(role, hydrogen, atoms, bonds, torsional=False):
    bond_rows = sorted((min(left, right), max(left, right)) for left, right in bonds)
    root = (0,) if torsional else range(len(atoms)) if role == 2 else ()
    branch_rows = u64s(1, 0, 1) + b"\x00" + u64s(2, 1, 2) if torsional else u64s(0)
    torsdof = int(torsional) if role == 2 else None
    return digest(
        "topology", text("fdmol-v1"), bytes((role,)), text("vina-xs-bb64e5e-v1"),
        bytes((hydrogen,)), u64s(len(atoms)), b"".join(atoms), u64s(len(bond_rows)),
        *(u64s(left, right) + bytes((1, 0, int(torsional and (left, right) == (0, 1))))
          for left, right in bond_rows),
        u64s(len(root), *root), branch_rows, optional(torsdof, u64s),
    )

def conformer(topology_id, frame, coordinates):
    return digest("conformer", text(topology_id), text(frame), u64s(len(coordinates)),
                  *(f64s(*point) for point in coordinates))


def request(receptor, ligand, names=("αβ", "γ"), spacing=0.25, seeds=(13, 144),
            proposals=250, refinement=b"refine-3"):
    policy_payloads = (
        (1, b"vina-objective"), (2, b"halton"), (3, b"mc"), (4, b"bfgs"),
        (5, b"rmsd"), (6, refinement), (8, b"dock-ref"),
    )
    objective = b"\x01" if spacing is None else b"\x02" + f64s(spacing)
    return digest(
        "request", b"\x01", text(receptor), text(ligand), *(text(name) for name in names),
        text(hashlib.sha256(b"parameters-v1").hexdigest()), objective,
        b"\x01" + f64s(-0.0, 4.0, -4.0, 10.0, 12.0, 14.0, 1000.0),
        u64s(len(seeds), *seeds, 4, proposals, 123, 9), u64s(len(policy_payloads)),
        *(bytes((tag,)) + text(hashlib.sha256(payload).hexdigest())
          for tag, payload in policy_payloads),
    )


def float32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def golden_values():
    carbon = atom("C", "C", "C_P", None, 0.125, isotope=13)
    nitrogen = atom("N", "N", "N_D", 1, 0.625)
    hydrogen = atom("H", "HD", None, None, 0.25, parent=1)
    atoms = (carbon, nitrogen, hydrogen)
    bonds = ((0, 1), (1, 2))
    ligand_top = topology(2, 1, atoms, bonds)
    receptor_top = topology(1, 1, (atom("O", "OA", "O_A", None, -0.5),), ())
    coords = ((0.0, float32(0.1), 0.5), (-2.0, 4.0, 8.0), (1.0, -1.0, 2.0 ** -149))
    ligand_conf = conformer(ligand_top, FRAME, coords)
    receptor_conf = conformer(receptor_top, FRAME, ((2.0, 4.0, 6.0),))
    task = text("실험/α") + u64s(17)
    candidate = u64s(2, 131)
    return {
        "topology": ligand_top,
        "topology-renamed": ligand_top,
        "topology-reordered-bonds": topology(2, 1, atoms, ((2, 1), (1, 0))),
        "topology-permuted": topology(
            2, 1, (nitrogen, carbon, atom("H", "HD", None, None, 0.25, parent=0)),
            ((0, 1), (0, 2)),
        ),
        "topology-neutral": topology(
            2, 1, (carbon, atom("N", "N", "N_D", 0, 0.625), hydrogen), bonds,
        ),
        "topology-formal-unknown": topology(
            2, 1, (carbon, atom("N", "N", "N_D", None, 0.625), hydrogen), bonds,
        ),
        "topology-partial-charge": topology(
            2, 1, (atom("C", "C", "C_P", None, 0.375, isotope=13), nitrogen, hydrogen), bonds,
        ),
        "topology-united-h": topology(2, 2, atoms, bonds),
        "topology-torsional": topology(2, 1, atoms, bonds, torsional=True),
        "topology-deprotonated": topology(
            2, 1, (carbon, atom("N", "N", "N_P", 0, -0.125)), ((0, 1),),
        ),
        "topology-receptor": receptor_top,
        "conformer-f32-widen": ligand_conf,
        "conformer-renamed": ligand_conf,
        "conformer-negative-zero": conformer(
            ligand_top, FRAME, ((-0.0, *coords[0][1:]), *coords[1:]),
        ),
        "conformer-decimal-f64": conformer(ligand_top, FRAME, ((0.0, 0.1, 0.5), *coords[1:])),
        "conformer-other-frame": conformer(ligand_top, "수용체/ά", coords),
        "conformer-receptor": receptor_conf,
        "request": request(receptor_conf, ligand_conf),
        "request-framing": request(receptor_conf, ligand_conf, names=("α", "βγ")),
        "request-direct": request(receptor_conf, ligand_conf, spacing=None),
        "request-seed-order": request(receptor_conf, ligand_conf, seeds=(144, 13)),
        "request-effort": request(receptor_conf, ligand_conf, proposals=251),
        "request-policy": request(receptor_conf, ligand_conf, refinement=b"refine-4"),
        "task": digest("task", task),
        "attempt": digest("attempt", task, u64s(0)),
        "attempt-retry": digest("attempt", task, u64s(1)),
        "pose": digest("pose", task, u64s(0), candidate, b"\x02"),
        "pose-retry": digest("pose", task, u64s(1), candidate, b"\x02"),
        "pose-refined": digest("pose", task, u64s(0), candidate, b"\x03", u64s(0)),
    }


class ResultIdentityTests(unittest.TestCase):
    def test_independent_v1_golden_values(self):
        rows = [line.split("\t") for line in VECTORS.read_text(encoding="utf-8").splitlines()
                if line and not line.startswith("#")]
        expected = dict(rows)
        self.assertEqual(len(expected), len(rows))
        self.assertEqual(golden_values(), expected)

    def test_only_intended_identities_coincide(self):
        values = golden_values()
        aliases = ("topology-renamed", "topology-reordered-bonds", "conformer-renamed")
        self.assertEqual(values["topology"], values["topology-renamed"])
        self.assertEqual(values["topology"], values["topology-reordered-bonds"])
        self.assertEqual(values["conformer-f32-widen"], values["conformer-renamed"])
        distinct = [value for name, value in values.items() if name not in aliases]
        self.assertEqual(len(set(distinct)), len(distinct))
