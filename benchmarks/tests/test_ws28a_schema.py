"""Independent check of the WS28-A result schema and canonical identities.

`benchmarks/schema/ws28a_schema_v1.json` is written by the Rust golden test
(`crates/fd-core/tests/ws28a_result_schema.rs`). This module recomputes every
schema fingerprint and every identity from the inventory and the fixture inputs
with its own implementation of the documented canonical encoding (stdlib only),
so a divergence in either language fails one of the two suites.
"""
import copy
import hashlib
import json
import struct
import unittest
from pathlib import Path

GOLDEN = Path(__file__).resolve().parents[1] / "schema" / "ws28a_schema_v1.json"


class Encoder:
    """Typed, length-framed, domain-separated stream (see result_schema.rs)."""

    def __init__(self, domain):
        self.b = bytearray()
        self.b += struct.pack("<Q", len(domain.encode())) + domain.encode()

    def str(self, v):
        raw = v.encode("utf-8")
        self.b += b"\x01" + struct.pack("<Q", len(raw)) + raw
        return self

    def u64(self, v):
        self.b += b"\x02" + struct.pack("<Q", int(v))
        return self

    def i32(self, v):
        self.b += b"\x03" + struct.pack("<i", int(v))
        return self

    def bool(self, v):
        self.b += b"\x04" + (b"\x01" if v else b"\x00")
        return self

    def f64_bits(self, bits):
        value = struct.unpack("<d", struct.pack("<Q", bits))[0]
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("non-finite")
        if value == 0.0:  # -0.0 is encoded as +0.0
            bits = 0
        self.b += b"\x05" + struct.pack("<Q", bits)
        return self

    def none(self):
        self.b += b"\x06"
        return self

    def some(self):
        self.b += b"\x07"
        return self

    def list(self, n):
        self.b += b"\x08" + struct.pack("<Q", int(n))
        return self

    def opt(self, value, put):
        if value is None:
            return self.none()
        self.some()
        return put(value)

    def sha256(self):
        return "sha256:" + hashlib.sha256(bytes(self.b)).hexdigest()

    def fnv64(self):
        h = 0xCBF29CE484222325
        for byte in self.b:
            h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        return "fnv64:%016x" % h


def bits_of(text):
    return int(text, 16)


def encode_field(e, f):
    e.str(f["name"])
    encode_type(e, f["type"])
    e.bool(f["nullable"]).str(f["unit"]).str(f["semantic"])


def encode_type(e, t):
    if isinstance(t, str):
        e.str(t)
    elif "list" in t:
        e.str("list")
        encode_field(e, t["list"])
    else:
        e.str("struct").list(len(t["struct"]))
        for f in t["struct"]:
            encode_field(e, f)


def table_fingerprint(schema, kind, table):
    e = Encoder("fd-result-schema-fingerprint-v1")
    e.str(schema["name"]).u64(schema["major"]).u64(schema["minor"])
    e.str(kind).list(len(table["key"]))
    for k in table["key"]:
        e.str(k)
    e.list(len(table["fields"]))
    for f in table["fields"]:
        encode_field(e, f)
    return e.sha256()


KINDS = ["molecules", "conformers", "tasks", "poses"]


def registry_fingerprint(golden):
    e = Encoder("fd-result-registry-fingerprint-v1").list(len(KINDS))
    for kind in KINDS:
        e.str(table_fingerprint(golden["schema"], kind, golden["tables"][kind]))
    return e.sha256()


def molecule_id(m):
    e = Encoder("fd-molecule-id-v1")
    e.str(m["role"]).str(m["prepared_schema"]).str(m["chemical_state_id"])
    e.opt(m["net_charge"], e.i32)
    e.str(m["hydrogen_policy"]).str(m["bond_source"]).list(len(m["atoms"]))
    for a in m["atoms"]:
        e.str(a["element"])
        e.opt(a["atom_name"], e.str)
        e.opt(a["serial"], e.u64)
        e.opt(a["formal_charge"], e.i32)
        e.opt(a["partial_charge"], lambda v: e.f64_bits(bits_of(v)))
        e.str(a["raw_type"])
        e.opt(a["isotope"], e.i32)
        e.str(a["h_state"])
    if m["bonds"] is None:
        e.none()
    else:
        bonds = sorted(
            [
                (min(int(b["atom_a"]), int(b["atom_b"])), max(int(b["atom_a"]), int(b["atom_b"])), b["order"], b["stereo"])
                for b in m["bonds"]
            ],
            key=lambda t: (t[0], t[1]),
        )
        e.some().list(len(bonds))
        for a, b, order, stereo in bonds:
            e.u64(a).u64(b).str(order)
            e.opt(stereo, e.str)
    if m["torsions"] is None:
        e.none()
    else:
        e.some().list(len(m["torsions"]))
        for t in m["torsions"]:
            e.u64(t["parent_atom"]).u64(t["child_atom"]).list(len(t["moving_atoms"]))
            for atom in t["moving_atoms"]:
                e.u64(atom)
    return e.sha256()


def conformer_id(c):
    e = Encoder("fd-conformer-id-v1")
    e.str(c["molecule_id"]).str(c["frame_id"]).u64(c["atom_count"]).list(len(c["coordinates"]))
    for v in c["coordinates"]:
        e.f64_bits(bits_of(v))
    return e.sha256()


def request_digest(r):
    e = Encoder("fd-request-digest-v1")
    e.str(r["operation"]).str(r["profile_id"]).str(r["profile_version"])
    e.str(r["parameter_digest"]).str(r["evaluation_mode"]).str(r["requested_precision"])
    e.opt(r["seed"], e.u64)
    e.str(r["input_ligand_id"])
    receptors = sorted(r["input_receptor_ids"])
    e.list(len(receptors))
    for x in receptors:
        e.str(x)
    policy = sorted(r["policy"], key=lambda kv: kv[0])
    e.list(len(policy))
    for k, v in policy:
        e.str(k).str(v)
    return e.sha256()


def execution_identity(x):
    e = Encoder("fd-execution-identity-v1")
    e.str(x["backend"])
    e.opt(x["device_name"], e.str)
    e.opt(x["driver_version"], e.str)
    e.opt(x["kernel_digest"], e.str)
    e.str(x["binary_version"]).str(x["observed_precision"]).str(x["rng_policy"])
    return e.sha256()


def pose_id(p):
    e = Encoder("fd-pose-id-v1")
    e.str(p["run_id"]).str(p["task_id"]).str(p["attempt_id"]).u64(p["candidate_id"]).str(p["stage"])
    return e.sha256()


def apply_ops(domain, ops):
    e = Encoder(domain)
    for op in ops:
        name = op[0]
        if name == "str":
            e.str(op[1])
        elif name == "u64":
            e.u64(op[1])
        elif name == "i32":
            e.i32(op[1])
        elif name == "bool":
            e.bool(op[1] == "true")
        elif name == "f64":
            e.f64_bits(bits_of(op[1]))
        elif name in ("none", "some"):
            getattr(e, name)()
        elif name == "list":
            e.list(op[1])
        else:
            raise ValueError(name)
    return e


class Ws28aSchemaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.golden = json.loads(GOLDEN.read_text(encoding="utf-8"))

    def test_fingerprints_follow_from_the_inventory(self):
        g = self.golden
        for kind in KINDS:
            self.assertEqual(table_fingerprint(g["schema"], kind, g["tables"][kind]), g["fingerprints"][kind])
        self.assertEqual(registry_fingerprint(g), g["fingerprints"]["registry"])

    def test_any_schema_change_changes_the_fingerprint(self):
        g = self.golden
        base = table_fingerprint(g["schema"], "poses", g["tables"]["poses"])
        for mutate in (
            lambda t: t["fields"][4].__setitem__("nullable", not t["fields"][4]["nullable"]),
            lambda t: t["fields"].reverse(),
            lambda t: t["fields"][0].__setitem__("unit", "m"),
            lambda t: t["fields"][1].__setitem__("semantic", "other"),
            lambda t: t["fields"].pop(),
            lambda t: t.__setitem__("key", t["key"][:1]),
        ):
            table = copy.deepcopy(g["tables"]["poses"])
            mutate(table)
            self.assertNotEqual(table_fingerprint(g["schema"], "poses", table), base)
        schema = dict(g["schema"], minor=g["schema"]["minor"] + 1)
        self.assertNotEqual(table_fingerprint(schema, "poses", g["tables"]["poses"]), base)

    def test_inventory_invariants(self):
        for kind, table in self.golden["tables"].items():
            names = [f["name"] for f in table["fields"]]
            self.assertEqual(len(names), len(set(names)), kind)
            by_name = {f["name"]: f for f in table["fields"]}
            for key in table["key"]:
                self.assertFalse(by_name[key]["nullable"], key)
        poses = {f["name"]: f for f in self.golden["tables"]["poses"]["fields"]}
        self.assertTrue(poses["rank"]["nullable"])
        coords = poses["coordinates_xyz"]
        self.assertFalse(coords["nullable"])
        self.assertEqual(coords["type"]["list"]["type"], "float64")
        self.assertFalse(coords["type"]["list"]["nullable"])
        self.assertEqual(coords["type"]["list"]["unit"], "angstrom")
        bonds = {f["name"]: f for f in self.golden["tables"]["molecules"]["fields"]}["bonds"]
        self.assertTrue(bonds["nullable"], "an unknown graph is null, not empty")

    def test_primitive_vectors(self):
        by_name = {}
        for v in self.golden["primitive_vectors"]:
            e = apply_ops(v["domain"], v["ops"])
            self.assertEqual(e.sha256(), v["sha256"], v["name"])
            self.assertEqual(e.fnv64(), v["fnv64"], v["name"])
            by_name[v["name"]] = v["sha256"]
        self.assertEqual(by_name["zero-positive"], by_name["zero-negative"])
        self.assertNotEqual(by_name["framing-a"], by_name["framing-b"])
        self.assertNotEqual(by_name["framing-a"], by_name["other-domain"])

    def test_molecule_ids(self):
        ids = {}
        for v in self.golden["molecule_vectors"]:
            self.assertEqual(molecule_id(v["identity"]), v["id"], v["name"])
            ids[v["name"]] = v["id"]
        base = ids["base"]
        for name in ("atom-order", "protonation", "formal-charge", "unknown-formal-charge",
                     "unknown-graph", "empty-graph", "unicode-nfc", "unicode-nfd"):
            self.assertNotEqual(ids[name], base, name)
        self.assertEqual(ids["bond-listing-order"], base)
        self.assertNotEqual(ids["unknown-graph"], ids["empty-graph"])
        self.assertNotEqual(ids["unicode-nfc"], ids["unicode-nfd"])

    def test_conformer_ids(self):
        ids = {}
        for v in self.golden["conformer_vectors"]:
            self.assertEqual(conformer_id(v), v["id"], v["name"])
            ids[v["name"]] = v["id"]
        self.assertEqual(ids["negative-zero"], ids["base"], "-0.0 shares the +0.0 identity")
        self.assertNotEqual(ids["one-ulp"], ids["base"])
        self.assertNotEqual(ids["other-frame"], ids["base"])
        negative = next(v for v in self.golden["conformer_vectors"] if v["name"] == "negative-zero")
        self.assertEqual(negative["coordinates"][0], "0x8000000000000000", "the stored bits keep the sign")

    def test_request_execution_and_pose_ids(self):
        ids = {}
        for v in self.golden["request_vectors"]:
            self.assertEqual(request_digest(v["request"]), v["digest"], v["name"])
            ids[v["name"]] = v["digest"]
        self.assertEqual(ids["receptor-order"], ids["base"])
        self.assertNotEqual(ids["seed"], ids["base"])
        self.assertNotEqual(ids["no-seed"], ids["base"])
        executions = {}
        for v in self.golden["execution_vectors"]:
            self.assertEqual(execution_identity(v["execution"]), v["id"], v["name"])
            executions[v["name"]] = v["id"]
        self.assertNotEqual(executions["cpu"], executions["gpu"])
        self.assertTrue(set(executions.values()).isdisjoint(ids.values()))
        poses = {}
        for v in self.golden["pose_id_vectors"]:
            self.assertEqual(pose_id(v), v["id"], v["name"])
            poses[v["name"]] = v["id"]
        self.assertEqual(len(set(poses.values())), len(poses))


if __name__ == "__main__":
    unittest.main()
