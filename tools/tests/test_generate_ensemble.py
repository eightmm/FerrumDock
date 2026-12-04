"""Offline E20-04 tests. The optional chemistry adapter is mocked."""
import json
import math
import subprocess
import sys
import tempfile
import unittest
from importlib.metadata import PackageNotFoundError
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tools import generate_ensemble as gen

ROOT = Path(__file__).resolve().parents[2]
LIGAND = ROOT / "fixtures/one_torsion_ligand.fdmol"
RECEPTOR = ROOT / "fixtures/mini_receptor.fdmol"


class Workspace(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="fd-ensemble-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.ligand = gen.read_prepared(LIGAND, "ligand", gen.MAX_SNAPSHOT)
        self.receptor = gen.read_prepared(RECEPTOR, "receptor", gen.MAX_SNAPSHOT)

    def args(self, *args, role="ligand", ref=None, out="bundle"):
        reference = {"ligand": LIGAND, "receptor": RECEPTOR}[role] if ref is None else ref
        return gen.parser().parse_args([
            role, "--reference", "original", str(reference), "--state-id", "state",
            "--frame", "pocket", "--center", "3,0,0", "--size", "16,16,16",
            "--out", str(self.root / out), *map(str, args),
        ])

    def write_member(self, name, prepared, pdbqt=None, manifest=None):
        directory = self.root / name
        directory.mkdir()
        pdbqt = prepared.pdbqt if pdbqt is None else pdbqt
        manifest = prepared.manifest if manifest is None else manifest
        (directory / "molecule.pdbqt").write_bytes(pdbqt)
        fdmol = directory / "molecule.fdmol"
        fdmol.write_bytes(gen.rewrite_fdmol(manifest, pdbqt))
        return fdmol

    def rotate(self, name, prepared, axis, moving, degrees):
        points = {number: atom.xyz for number, atom in prepared.atoms.items()}
        base = points[axis[0]]
        direction = gen.unit(gen.sub(points[axis[1]], base))
        c = math.cos(math.radians(degrees))
        s = math.sin(math.radians(degrees))
        for number in moving:
            vector = gen.sub(points[number], base)
            perpendicular = gen.cross(direction, vector)
            projection = gen.dot(direction, vector)
            points[number] = tuple(p + c*v + s*w + (1-c)*projection*d
                                   for p, v, w, d in zip(base, vector, perpendicular, direction))
        pdbqt = gen.with_coordinates(prepared, points).pdbqt
        return self.write_member(name, prepared, pdbqt=pdbqt)

    def ligand_rotamer(self, name, degrees):
        return self.rotate(name, self.ligand, (5, 8), (11, 12), degrees)

    def provenance(self, out="bundle"):
        return json.loads((self.root / out / "generation.json").read_text())


class PreparedBuilder(Workspace):
    def test_build_and_repeat_without_optional_import(self):
        alt = self.ligand_rotamer("alt", 120)
        other = self.ligand_rotamer("other", -120)
        with mock.patch.object(gen.prep, "load_backend", side_effect=AssertionError("optional import")):
            first, kept, examined = gen.run(self.args("--member", "b", other, "--member", "a", alt,
                                                      "--min-rmsd", "0.1"))
            second, _, _ = gen.run(self.args("--member", "a", alt, "--member", "b", other,
                                             "--min-rmsd", "0.1", out="repeat"))
        self.assertEqual((kept, examined), (3, 3))
        self.assertEqual(first.read_bytes(), second.read_bytes())
        self.assertEqual(self.provenance(), self.provenance("repeat"))
        manifest = first.read_text()
        self.assertIn("reference=original\n", manifest)
        self.assertIn("atom a a12 12\n", manifest)
        self.assertIn("member a members/a/molecule.fdmol external-prepared\n", manifest)
        snap = first.parent / "members/original/molecule.fdmol"
        snapshot = gen.read_prepared(snap, "ligand", gen.MAX_SNAPSHOT)
        self.assertEqual(snapshot.atoms, self.ligand.atoms)
        self.assertEqual(snapshot.bonds, self.ligand.bonds)
        self.assertEqual(self.provenance()["ensemble_sha256"], gen.prep.sha256(first.read_bytes()))

    def test_consumed_record_grammar(self):
        for name, replace_from, replace_to in (
            ("tab", b"role ligand", b"role\tligand"),
            ("flags", b"aromatic=false rotatable=true", b"rotatable=true aromatic=false"),
            ("manifest-length", b"# Synthetic", b"#" * 4097 + b"\n# Synthetic"),
        ):
            with self.subTest(name=name):
                path = self.write_member(name, self.ligand)
                path.write_bytes(path.read_bytes().replace(replace_from, replace_to))
                with self.assertRaises(ValueError):
                    gen.run(self.args(ref=path, out=name + "-out"))
                self.assertFalse((self.root / (name + "-out")).exists())
        for length in (4096, 4097):
            # The snapshot limit includes the CR byte in a CRLF line.
            line = b"REMARK ".ljust(length - 1) + b"\r\n"
            path = self.write_member(str(length), self.ligand, line + self.ligand.pdbqt)
            if length == 4096:
                gen.run(self.args(ref=path))
            else:
                with self.assertRaisesRegex(ValueError, "4096"):
                    gen.run(self.args(ref=path, out="oversize"))

    def test_reference_bond_and_angle_sanity(self):
        points = {i: a.xyz for i, a in self.receptor.atoms.items()}
        ca = points[103]
        cb = points[106]
        for name, location, message in (
            ("short", tuple(x + 0.8*d for x, d in zip(ca, gen.unit(gen.sub(cb, ca)))), "bond length"),
            ("linear", (ca[0] + 1.43, ca[1], ca[2] + 0.52), "bond angle"),
        ):
            shift = gen.sub(location, cb)
            xyz = points | {i: tuple(x + d for x, d in zip(points[i], shift)) for i in (106, 107, 108)}
            path = self.write_member(name, self.receptor, gen.with_coordinates(self.receptor, xyz).pdbqt)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, message):
                gen.run(self.args("--mobile", 106, role="receptor", ref=path, out=name + "-out"))
        xyz = {i: a.xyz for i, a in self.ligand.atoms.items()}
        xyz[2] = (-1.47, 0, 0)
        path = self.write_member("long", self.ligand, gen.with_coordinates(self.ligand, xyz).pdbqt)
        with self.assertRaisesRegex(ValueError, "bond length"):
            gen.run(self.args(ref=path))

    def test_meeko_source_maps_survive_canonicalization(self):
        ref = self.write_member("reference", self.ligand, b"REMARK INDEX MAP 1 2 2 5\n" + self.ligand.pdbqt)
        alt = self.write_member("conflict", self.ligand, b"REMARK INDEX MAP 2 2 1 5\n" + self.ligand.pdbqt)
        mapping = self.root / "map.json"
        mapping.write_text(json.dumps({i: i for i in self.ligand.atoms}))
        for extra in ((), ("--atom-map", "alt", mapping)):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "INDEX MAP"):
                gen.run(self.args("--member", "alt", alt, *extra, ref=ref, out="conflict-" + str(len(extra))))
        # A namespace can first appear after the reference.
        with self.assertRaisesRegex(ValueError, "INDEX MAP"):
            gen.run(self.args("--member", "one", ref, "--atom-map", "one", mapping,
                              "--member", "two", alt, "--atom-map", "two", mapping))
        with self.assertRaisesRegex(ValueError, "provide --atom-map"):
            gen.run(self.args("--member", "alt", LIGAND, ref=ref))
        gen.run(self.args("--member", "alt", LIGAND, "--atom-map", "alt", mapping, ref=ref))
        ambiguous = self.write_member("names", self.ligand, b"ROOT" + self.ligand.pdbqt.split(b"ROOT", 1)[1]
                                      .replace(b" C2 ", b" C1 "))
        with self.assertRaisesRegex(ValueError, "provide --atom-map"):
            gen.run(self.args("--member", "copy", ambiguous, ref=ambiguous, out="ambiguous"))
        conflict = self.ligand.pdbqt.replace(b"IDX 1 2 2 5", b"IDX 2 2 1 5")
        path = self.write_member("smiles-map", self.ligand, conflict)
        with self.assertRaisesRegex(ValueError, "SMILES IDX"):
            gen.run(self.args("--member", "alt", path, "--atom-map", "alt", mapping, out="smiles"))

    def test_distinct_input_namespace_requires_explicit_map(self):
        ref = self.write_member("ref", self.ligand, b"REMARK INDEX MAP 1 2 2 5\n" + self.ligand.pdbqt)
        alt = self.write_member("alt", self.ligand, b"REMARK INDEX MAP 2 2 1 5\n" + self.ligand.pdbqt,
                                self.ligand.manifest.replace(b"synthetic-one-torsion-ligand", b"another-input"))
        with self.assertRaisesRegex(ValueError, "provide --atom-map"):
            gen.run(self.args("--member", "alt", alt, ref=ref))
        explicit = self.root / "map.json"
        explicit.write_text(json.dumps({i: i for i in self.ligand.atoms}))
        _, kept, _ = gen.run(self.args("--member", "alt", alt, "--atom-map", "alt", explicit, ref=ref))
        self.assertEqual(kept, 1)
        row = self.provenance()["members"]["alt"]
        self.assertEqual(row["source_map_counts"]["INDEX MAP"], 2)
        self.assertEqual(row["explicit_atom_map_sha256"], gen.prep.sha256(explicit.read_bytes()))

    def test_stereo_source_declaration_and_map(self):
        pdbqt = self.ligand.pdbqt
        for n, (old, new) in enumerate((
            (b"SMILES CCCO", b"SMILES CCCO |wU:1.1|"),
            (b"SMILES CCCO", b"SMILES C[C@SP1]CO"),
            (b"SMILES CCCO", b"SMILES C[C@H](N)O"),
            (b"SMILES CCCO", b"SMILES [C@H](C)CO"),
        )):
            path = self.write_member(f"stereo{n}", self.ligand, pdbqt.replace(old, new))
            with self.subTest(declaration=new), self.assertRaises(ValueError):
                gen.run(self.args(ref=path, out=f"bad{n}"))
        pinned = ROOT / "fixtures/pdb_complexes/1stp/ligand.fdmol"
        reference = gen.read_prepared(pinned, "ligand", gen.MAX_SNAPSHOT)
        flipped = self.write_member("flipped", reference, reference.pdbqt.replace(b"[C@@H]", b"[C@H]", 1))
        with self.assertRaisesRegex(ValueError, "stereo declaration differs"):
            gen.run(self.args("--member", "alt", flipped, ref=pinned))
        # A proper rotation preserves declared stereo after PDBQT re-rounding.
        rotated = gen.with_coordinates(reference, {i: (-a.xyz[1], a.xyz[0], a.xyz[2])
                                                   for i, a in reference.atoms.items()})
        path = self.write_member("rotated", rotated)
        explicit = self.root / "map.json"
        explicit.write_text(json.dumps({i: i for i in reference.atoms}))
        _, kept, _ = gen.run(self.args("--member", "rot", path, "--atom-map", "rot", explicit, ref=pinned))
        self.assertEqual(kept, 1)

    def test_terminal_swap_deduplicates_without_changing_source_ids(self):
        numbered = self.ligand.pdbqt.split(b"ROOT\n", 1)[1]
        line = numbered.splitlines()[0]
        twins = b"".join(line[:6] + f"{i:5d}  C{i} ".encode() + line[17:30]
                         + gen.pos_text((2.04, -0.72, z)).encode() + line[54:] + b"\n"
                         for i, z in ((30, 1.25), (31, -1.25)))
        pdbqt = b"ROOT\n" + numbered.replace(b"ENDROOT", twins + b"ENDROOT")
        manifest = self.ligand.manifest + b"".join(
            f"bond 5 {i} single aromatic=false rotatable=false\n".encode() for i in (30, 31))
        ref = self.write_member("twins", self.ligand, pdbqt, manifest)
        prepared = gen.read_prepared(ref, "ligand", gen.MAX_SNAPSHOT)
        points = {i: atom.xyz for i, atom in prepared.atoms.items()}
        points[30], points[31] = points[31], points[30]
        heavy = [i for i, a in prepared.atoms.items() if a.element != "H"]
        self.assertGreater(gen.rmsd([prepared.atoms[i].xyz for i in heavy],
                                    [points[i] for i in heavy], True), 0.5)
        swapped = gen.with_coordinates(prepared, points)
        duplicate = self.write_member("swapped", swapped)
        distinct = self.rotate("rotated", swapped, (5, 8), (11, 12), 160)
        output, kept, _ = gen.run(self.args("--member", "dup", duplicate, "--member", "rot", distinct,
                                            "--min-rmsd", "0.25", ref=ref))
        self.assertEqual(kept, 2)
        self.assertLess(self.provenance()["members"]["dup"]["rmsd_angstrom"], 1e-6)
        self.assertIn("atom rot a30 30\n", output.read_text())
        self.assertEqual((output.parent / "members/rot/molecule.pdbqt").read_bytes(),
                         distinct.with_name("molecule.pdbqt").read_bytes())
        # An isotope label distinguishes these otherwise interchangeable leaves.
        isotope = replace(prepared, metadata=prepared.metadata | {30: {"isotope": 13}})
        orders = gen.diversity_orders(isotope, gen.adjacent(isotope.atoms, isotope.bonds), heavy)
        self.assertTrue(all(order[heavy.index(30)] == 30 for order in orders))

    def test_rigid_copy_deduplicates_in_ligand_frame(self):
        moved = {i: (-a.xyz[1] + 17, a.xyz[0] + 5, a.xyz[2] - 2)
                 for i, a in self.ligand.atoms.items()}
        path = self.write_member("translated", self.ligand, gen.with_coordinates(self.ligand, moved).pdbqt)
        _, kept, _ = gen.run(self.args("--member", "translated", path, "--min-rmsd", "0.01"))
        self.assertEqual(kept, 1)
        self.assertEqual(self.provenance()["members"]["translated"]["status"], "rmsd-duplicate")

    def test_no_reflection_in_rmsd(self):
        points = [(0, 0, 0), (1, 0, 0), (0, 2, 0), (0, 0, 3)]
        reflected = [(-x, y, z) for x, y, z in points]
        self.assertGreater(gen.rmsd(points, reflected, True), 0.5)
        self.assertEqual(gen.rmsd(points, reflected, False), 1.0)
        self.assertAlmostEqual(gen.rmsd(points, points, True), 0.0, places=7)
        self.assertEqual(gen.rmsd([(4, 3, 2)], [(9, 1, 8)], True), 0.0)

    def test_local_geometry_rejects_tetrahedral_and_double_bond_inversion(self):
        before = {0: (0, 0, 0), 1: (0.8, 0.8, 0.8), 2: (-0.8, -0.8, 0.8),
                  3: (-0.8, 0.8, -0.8), 4: (1.2, -1.2, -1.2)}
        atoms = {i: gen.Atom("", ad_type, 0, before[i]) for i, ad_type in enumerate(("C", "F", "Cl", "Br", "I"))}
        bonds = {(0, i): ("single", False, False) for i in range(1, 5)}
        reference = replace(self.ligand, atoms=atoms, bonds=bonds, metadata={})
        graph = gen.adjacent(atoms, bonds)
        mirror = {i: (x, y, -z) for i, (x, y, z) in before.items()}
        with self.assertRaisesRegex(ValueError, "local stereochemistry"):
            gen.check_geometry(reference, graph, gen.stereo_labels(reference, graph), before, mirror, set(atoms))

        before = {0: (0, 0, 0), 1: (1.35, 0, 0), 2: (-0.7, 1, 0), 3: (2, 1.50, 0)}
        atoms = {i: gen.Atom("", ad_type, 0, before[i]) for i, ad_type in enumerate(("C", "C", "F", "Cl"))}
        bonds = {(0, 1): ("double", False, False), (0, 2): ("single", False, False),
                 (1, 3): ("single", False, False)}
        reference = replace(reference, atoms=atoms, bonds=bonds)
        graph = gen.adjacent(atoms, bonds)
        flipped = before | {3: (2, -1.50, 0)}
        with self.assertRaisesRegex(ValueError, "double-bond stereochemistry"):
            gen.check_geometry(reference, graph, gen.stereo_labels(reference, graph), before, flipped, set(atoms))

        for degrees in (29, 31, 50):
            theta = math.radians(degrees)
            twisted = before | {3: (2, 1.50*math.cos(theta), 1.50*math.sin(theta))}
            args = reference, graph, gen.stereo_labels(reference, graph), before, twisted, set(atoms)
            if degrees < 30:
                gen.check_geometry(*args)
            else:
                with self.subTest(degrees=degrees), self.assertRaisesRegex(ValueError, "double-bond"):
                    gen.check_geometry(*args)

    def test_receptor_alternate_keeps_common_frame_and_mobile_rows(self):
        alt = self.rotate("ser", self.receptor, (103, 106), (107, 108), 90)
        argv = ("--member", "ser", alt, "--mobile", 107, "--mobile", 108, "--min-rmsd", "0.1")
        result, kept, _ = gen.run(self.args(*argv, role="receptor"))
        self.assertEqual(kept, 2)
        self.assertIn("mobile a107\nmobile a108\n", result.read_text())
        self.assertEqual(self.provenance()["policy"]["rmsd_metric"], "receptor-frame-mobile-heavy")
        with self.assertRaisesRegex(ValueError, "fixed receptor atom"):
            gen.run(self.args("--member", "ser", alt, role="receptor", out="fixed"))
        with self.assertRaisesRegex(ValueError, "anchored standard"):
            gen.run(self.args("--mobile", 103, role="receptor", out="backbone"))
        self.assertFalse((self.root / "fixed").exists())
        self.assertFalse((self.root / "backbone").exists())

    def test_renumbered_and_reordered_atoms_require_explicit_map(self):
        alternate = gen.read_prepared(self.ligand_rotamer("moved", 120), "ligand", gen.MAX_SNAPSHOT)
        mapping = {i: i + 100 for i in alternate.atoms}
        lines = []
        for line in alternate.pdbqt.decode().splitlines():
            if line.startswith("ATOM"):
                line = line[:6] + f"{mapping[int(line[6:11])]:5d}" + line[11:]
            elif line.startswith(("BRANCH", "ENDBRANCH")):
                kind, a, b = line.split()
                line = f"{kind} {mapping[int(a)]} {mapping[int(b)]}"
            elif line.startswith(("REMARK SMILES IDX", "REMARK H PARENT")):
                kind = line.split()[:3]
                pairs = line.split()[3:]
                line = " ".join(kind + [f"{i} {mapping[int(j)]}" for i, j in zip(pairs[::2], pairs[1::2])])
            lines.append(line)
        start = lines.index("ROOT") + 1
        lines[start:start + 2] = reversed(lines[start:start + 2])
        manifest = alternate.manifest.decode()
        for old, new in mapping.items():
            manifest = manifest.replace(f"atom {old} ", f"atom {new} ").replace(
                f"bond {old} ", f"bond {new} ").replace(f"retained_parent={old}", f"retained_parent={new}")
        parts = []
        for line in manifest.splitlines():
            fields = line.split()
            if fields and fields[0] == "bond":
                fields[2] = str(mapping[int(fields[2])])
                line = " ".join(fields)
            parts.append(line)
        moved = self.write_member("renumbered", alternate, ("\n".join(lines) + "\n").encode(),
                                  ("\n".join(parts) + "\n").encode())
        with self.assertRaisesRegex(ValueError, "provide --atom-map"):
            gen.run(self.args("--member", "moved", moved))
        map_path = self.root / "map.json"
        map_path.write_text('{"2":102,"2":105}')
        with self.assertRaisesRegex(ValueError, "duplicate JSON"):
            gen.run(self.args("--member", "moved", moved, "--atom-map", "moved", map_path))
        map_path.write_text(json.dumps(mapping | {2: 105}))
        with self.assertRaisesRegex(ValueError, "complete bijection"):
            gen.run(self.args("--member", "moved", moved, "--atom-map", "moved", map_path))
        map_path.write_text(json.dumps(mapping))
        result, kept, _ = gen.run(self.args("--member", "moved", moved, "--atom-map", "moved", map_path,
                                            "--min-rmsd", "0.1"))
        self.assertEqual(kept, 2)
        self.assertIn("atom moved a2 102\n", result.read_text())

    def test_invalid_digest_chemistry_and_local_geometry_leave_no_bundle(self):
        alt = self.ligand_rotamer("alt", 120)
        bad = self.write_member("digest-bad", self.ligand)
        (bad.parent / "molecule.pdbqt").write_bytes(self.ligand.pdbqt + b"REMARK tampered\n")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            gen.run(self.args("--member", "bad", bad))
        charged = self.ligand.pdbqt.replace(b"0.030 C", b"0.130 C")
        bad = self.write_member("wrong-charge", self.ligand, charged)
        with self.assertRaisesRegex(ValueError, "different chemistry"):
            gen.run(self.args("--member", "bad", bad))
        bad = self.write_member("wrong-graph", self.ligand, manifest=self.ligand.manifest.replace(
            b"bond 8 11 single", b"bond 8 11 double"))
        with self.assertRaisesRegex(ValueError, "graph differs"):
            gen.run(self.args("--member", "bad", bad))
        points = {i: atom.xyz for i, atom in self.ligand.atoms.items()}
        points[5] = (0.4, 0.0, 0.0)
        bad = self.write_member("stretched", self.ligand, gen.with_coordinates(self.ligand, points).pdbqt)
        with self.assertRaisesRegex(ValueError, "bond length"):
            gen.run(self.args("--member", "bad", bad, "--member", "alt", alt))
        self.assertFalse((self.root / "bundle").exists())

    def test_clash_filter_and_reference_protection(self):
        wide = self.ligand_rotamer("wide", 180)
        same = self.write_member("same", self.ligand)
        # Use the two measured nonexcluded distances to exercise both sides of the filter.
        alternate = gen.read_prepared(wide, "ligand", gen.MAX_SNAPSHOT)
        direct_distance = lambda m: math.dist(m.atoms[2].xyz, m.atoms[11].xyz)
        values = [direct_distance(m) for m in (self.ligand, alternate)]
        threshold = str(sum(values) / 2)
        self.assertNotEqual(*values)
        args = self.args("--member", "wide", wide, "--member", "same", same,
                         "--clash-distance", threshold, "--min-rmsd", "0.1")
        gen.run(args)
        statuses = self.provenance()["members"]
        self.assertEqual(statuses["original"]["status"], "retained-reference")
        if values[0] < values[1]:
            self.assertIn("clash_reference_serials", statuses["original"])
            self.assertEqual(statuses["same"]["status"], "clash")
            self.assertEqual(statuses["wide"]["status"], "retained")
        else:
            self.assertEqual(statuses["wide"]["status"], "clash")
            self.assertEqual(statuses["same"]["status"], "rmsd-duplicate")

    def test_comparable_energy_window_and_cap(self):
        first, second = self.ligand_rotamer("first", 130), self.ligand_rotamer("second", -120)
        same = self.write_member("copy", self.ligand)
        opts = ("--member", "first", first, "--member", "second", second, "--member", "copy", same,
                "--energy-label", "FF", "kcal-per-mol", "common-zero", "--energy", "original", 50,
                "--energy", "first", -5, "--energy", "second", -5, "--energy", "copy", 0)
        gen.run(self.args(*opts, "--max-members", 2, "--energy-window", 1, "--min-rmsd", "0.1"))
        rows = self.provenance()["members"]
        self.assertEqual([rows[i]["status"] for i in ("original", "first", "second", "copy")],
                         ["retained-reference", "retained", "member-cap", "energy-window"])
        self.assertEqual(rows["original"]["energy"], 50)
        self.assertEqual(self.provenance()["policy"]["energy"]["reference"], "common-zero")
        with self.assertRaisesRegex(ValueError, "every input member"):
            gen.run(self.args(*opts[:-3], out="incomplete"))
        with self.assertRaisesRegex(ValueError, "comparable energies"):
            gen.run(self.args("--energy-window", 1, out="no-model"))
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            gen.run(self.args(*opts[:-1], "nan", out="nonfinite"))

    def test_bounds_and_atomic_no_clobber(self):
        with mock.patch.object(gen, "MAX_SNAPSHOT", 10):
            with self.assertRaisesRegex(ValueError, "byte budget"):
                gen.run(self.args())
        with self.assertRaisesRegex(ValueError, "max-members"):
            gen.run(self.args("--max-members", 33))
        with self.assertRaisesRegex(ValueError, "at most 128 inputs"):
            gen.run(self.args(*[v for i in range(128) for v in ("--member", f"extra{i}", LIGAND)]))
        out = self.root / "bundle"
        out.symlink_to(self.root / "missing")
        with self.assertRaisesRegex(ValueError, "already exists"):
            gen.run(self.args())
        self.assertTrue(out.is_symlink())
        raced = self.root / "race"
        actual_publish = gen.prep.publish_directory

        def concurrent_publish(stage, dest):
            dest.mkdir()
            (dest / "keep").write_text("concurrent")
            actual_publish(stage, dest)

        with mock.patch.object(gen.prep, "publish_directory", side_effect=concurrent_publish):
            with self.assertRaisesRegex(ValueError, "already exists"):
                gen.run(self.args(out="race"))
        self.assertEqual([file.name for file in raced.iterdir()], ["keep"])
        self.assertEqual(list(self.root.glob(".fd-ensemble-*")), [])

    def test_entry_point_prints_manifest_path(self):
        argv = ["ligand", "--reference", "original", str(LIGAND), "--state-id", "sample",
                "--frame", "pocket", "--center", "3,0,0", "--size", "16,16,16",
                "--out", str(self.root / "command")]
        execution = subprocess.run([sys.executable, str(ROOT / "tools/generate_ensemble.py"), *argv],
                                   check=True, capture_output=True, text=True, timeout=20)
        self.assertIn("ensemble.fdensemble (1 retained / 1 inputs and attempts)", execution.stdout)
        self.assertEqual(execution.stderr, "")


class FakeMolecule:
    def __init__(self, atoms, points):
        self.atoms = atoms
        self.points = points
        self.seed = 0

    def GetNumAtoms(self):
        return len(self.atoms)

    def GetRingInfo(self):
        return SimpleNamespace(AtomRings=lambda: ())

    def GetStereoGroups(self):
        return ()

    def GetAtomWithIdx(self, index):
        atom = self.atoms[index]
        return SimpleNamespace(GetSymbol=lambda: atom.element, GetAtomicNum=lambda: 1 if atom.element == "H" else 6,
                               GetFormalCharge=lambda: 0, GetIsotope=lambda: 0)

    def GetConformer(self):
        return SimpleNamespace(GetAtomPosition=lambda i: self.points[i])

    def RemoveAllConformers(self):
        self.points = None


class OptionalGenerator(Workspace):
    def test_missing_and_wrong_package_pin_never_import_backend(self):
        options = self.args("--etkdg", 2, "--source-sdf", "absent.sdf", "--preparation-json", "absent.json")
        for error, message in ((PackageNotFoundError("rdkit"), "missing rdkit"),
                               (None, "unsupported rdkit 0.0; expected")):
            with self.subTest(message=message):
                with mock.patch.object(gen.prep, "version", return_value="0.0", side_effect=error):
                    with self.assertRaisesRegex(ValueError, "requires pinned rdkit==.*" + message):
                        gen.run(options)
                self.assertFalse((self.root / "bundle").exists())

    def source_fixture(self):
        manifest = self.ligand.manifest.replace(b"preparation_tool hand-authored-synthetic",
                                                b"preparation_tool rdkit+meeko")
        version = " ".join(f"{key}-{value}" for key, value in gen.prep.PINNED.items())
        manifest = manifest.replace(b"preparation_version 1", f"preparation_version {version}".encode())
        manifest = manifest.replace(b"atom 12 retained_parent", b"atom 12 formal_charge=0 retained_parent")
        manifest += "".join(f"atom {i} formal_charge=0\n" for i in self.ligand.atoms if i != 12).encode()
        fdmol = self.write_member("source", self.ligand, manifest=manifest)
        prepared = gen.read_prepared(fdmol, "ligand", gen.MAX_SNAPSHOT)
        sdf = self.root / "source.sdf"
        sdf.write_bytes(b"authoritative mock 3D SDF\n")
        serials = [11, 2, 12, 8, 5]
        rows = [{"backend_atom_index": i, "source_atom_index": i, "prepared_serial": number,
                 "element": prepared.atoms[number].element, "generated_hydrogen": False,
                 "merged_into_serial": None} for i, number in enumerate(serials)]
        provenance = {
            "schema": "fd-raw-preparation-v1", "role": "ligand", "versions": gen.prep.PINNED,
            "source": {"format": "sdf", "sha256": gen.prep.sha256(sdf.read_bytes())},
            "policy": prepared.headers["preparation_options"],
            "fdmol_sha256": gen.prep.sha256(prepared.manifest), "pdbqt_sha256": gen.prep.sha256(prepared.pdbqt),
            "details": {"geometry": "preserved_3d", "canonical_isomeric_smiles": "CCCO",
                        "formal_charge": 0, "record_index_zero_based": 2, "atom_map": list(reversed(rows))},
        }
        meta = self.root / "preparation.json"
        meta.write_text(json.dumps(provenance))
        return fdmol, sdf, meta, serials, provenance

    def test_source_index_map_must_match_pinned_preparation_map(self):
        fdmol, sdf, meta, serials, provenance = self.source_fixture()
        prepared = gen.read_prepared(fdmol, "ligand", gen.MAX_SNAPSHOT)
        pdbqt = b"REMARK INDEX MAP 1 5\n" + prepared.pdbqt  # backend index 0 is serial 11
        path = self.write_member("index-conflict", prepared, pdbqt)
        prepared = gen.read_prepared(path, "ligand", gen.MAX_SNAPSHOT)
        provenance.update(pdbqt_sha256=gen.prep.sha256(pdbqt), fdmol_sha256=gen.prep.sha256(path.read_bytes()))
        meta.write_text(json.dumps(provenance))
        original = FakeMolecule([self.ligand.atoms[i] for i in serials], [self.ligand.atoms[i].xyz for i in serials])
        chem = SimpleNamespace(FindPotentialStereo=lambda _: ())
        expected = {pair: (order, rotatable) for pair, (order, _, rotatable) in prepared.bonds.items()}
        with (mock.patch.object(gen.prep, "Chem", chem, create=True),
              mock.patch.object(gen.prep, "ligand_from_input", return_value=(original, 2, 5, "CCCO", 0)),
              mock.patch.object(gen.prep, "graph_from", return_value=(expected, {12: 11})),
              self.assertRaisesRegex(ValueError, "INDEX MAP conflicts")):
            gen.verified_source(gen.Member("original", prepared, {}),
                                self.args("--source-sdf", sdf, "--preparation-json", meta))

    def test_mock_generation_preserves_authoritative_atom_map_and_provenance(self):
        fdmol, sdf, meta, serials, provenance = self.source_fixture()
        alt = gen.read_prepared(self.ligand_rotamer("conformer", 120), "ligand", gen.MAX_SNAPSHOT)
        original = FakeMolecule([self.ligand.atoms[i] for i in serials], [self.ligand.atoms[i].xyz for i in serials])
        params_used = []

        def embed(mol, params):
            params_used.append(vars(params))
            if params.randomSeed == 2:
                return -1
            mol.seed = params.randomSeed
            mol.points = [alt.atoms[i].xyz for i in serials]
            return 0

        def force(mol, _):
            return SimpleNamespace(Minimize=lambda **kw: int(kw["maxIts"] != gen.MMFF_ITERATIONS),
                                   CalcEnergy=lambda: 42.0 if not mol.seed else -1.0)

        chem = SimpleNamespace(
            Mol=lambda mol: FakeMolecule(mol.atoms, mol.points), FindPotentialStereo=lambda _: (),
            AssignStereochemistryFrom3D=mock.Mock(), MolToSmiles=lambda mol, **kw: "CCCO",
            RemoveHs=lambda mol: mol,
        )
        all_chem = SimpleNamespace(ETKDGv3=SimpleNamespace, EmbedMolecule=embed,
                                   MMFFGetMoleculeProperties=lambda mol, **kw: kw["mmffVariant"],
                                   MMFFGetMoleculeForceField=force)
        expected_graph = {pair: (order, rotating) for pair, (order, _, rotating) in self.ligand.bonds.items()}
        opts = ("--etkdg", 3, "--source-sdf", sdf, "--preparation-json", meta, "--seed", gen.SEED_MAX,
                "--min-rmsd", "0.1")
        with (mock.patch.object(gen.prep, "load_backend") as load,
              mock.patch.object(gen.prep, "Chem", chem, create=True),
              mock.patch.object(gen.prep, "AllChem", all_chem, create=True),
              mock.patch.object(gen.prep, "ligand_from_input", return_value=(original, 2, 5, "CCCO", 0)) as raw,
              mock.patch.object(gen.prep, "graph_from", return_value=(expected_graph, {12: 11})) as graph):
            path, kept, attempted = gen.run(self.args(*opts, ref=fdmol))
            self.assertEqual((kept, attempted), (2, 4))
            load.assert_called_once_with()
            raw.assert_called_once_with(sdf.read_bytes(), "sdf", 2, False, None)
            graph.assert_called_once_with(original, dict(enumerate(serials)), frozenset({frozenset({5, 8})}))
            self.assertEqual(chem.AssignStereochemistryFrom3D.call_count, 3)
            self.assertEqual([p["randomSeed"] for p in params_used], [1, 2, 3])
            self.assertTrue(all(p["numThreads"] == 1 and p["maxIterations"] == gen.EMBED_ITERATIONS
                                and not p["useMacrocycleTorsions"] for p in params_used))
            self.assertIn("member etkdg-001 members/etkdg-001/molecule.fdmol rdkit-etkdgv3-mmff94", path.read_text())
            bundle = path.parent
            self.assertEqual((bundle / "members/etkdg-001/molecule.pdbqt").read_bytes(), alt.pdbqt)
            original_pdbqt = fdmol.with_name("molecule.pdbqt").read_bytes()
            self.assertEqual((bundle / "members/original/molecule.pdbqt").read_bytes(), original_pdbqt)
            report = self.provenance()
            self.assertEqual(report["optional_provider"]["versions"], gen.prep.PINNED)
            self.assertEqual(report["members"]["original"]["status"], "retained-reference")
            self.assertEqual(report["members"]["etkdg-002"]["status"], "embed-failed")
            self.assertEqual(report["members"]["etkdg-003"]["status"], "rmsd-duplicate")

            provenance["details"]["atom_map"][0]["prepared_serial"] = 2
            meta.write_text(json.dumps(provenance))
            with self.assertRaisesRegex(ValueError, "mapped reference coordinates"):
                gen.run(self.args(*opts, ref=fdmol, out="invalid-mapping"))
            self.assertFalse((self.root / "invalid-mapping").exists())


if __name__ == "__main__":
    unittest.main()
