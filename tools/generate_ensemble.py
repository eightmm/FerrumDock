r"""Build a bounded fdensemble-v1 bundle from prepared fdmol/PDBQT pairs.

Example (repeat --member ID FDMOL for additional conformers):
  python3 tools/generate_ensemble.py ligand --reference start fixtures/one_torsion_ligand.fdmol \
    --state-id ligand-v1 --frame pocket --center 3,0,0 --size 16,16,16 --out ligand-ensemble

Use the same frame and box for the receptor bundle. Canonical IDs are a<reference
serial>. Default correspondence requires the same molecule ID, ordered serials,
labels and comparable source declarations. Use an explicit map for ambiguous
labels or source namespaces. INDEX MAP is compared within a named input (fdmol molecule_id).
SMILES IDX refers to the atom order of the declared SMILES spelling.
For renumbering or reordering, --atom-map ID JSON accepts a complete JSON object
of reference serial strings to member serial integers. --mobile takes reference
serials. Ligand diversity can permute identical terminal heavy siblings on
saturated carbon in ligands without declared SMILES stereo, using up to 32
proper-rotation fits per comparison. Canonical
output IDs and coordinates always use the supplied correspondence. Source graphs, stereo, and common receptor frame must be established by
the preparer. FerrumDock remains the strict prepared-molecule/ensemble importer.

--etkdg requires the original 3D SDF and preparation.json produced by the pinned
external preparation record for the unchanged reference pair. It uses single-threaded
ETKDGv3 with MMFF94 and retains the original reference even if it fails a filter.
The output directory must be new. Publication uses the bridge's Linux no-clobber
operation. Inputs and results are local; the tool never installs dependencies.
"""
import argparse
import io
import json
import math
import os
import re
import stat
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError
from itertools import combinations, permutations, product
from pathlib import Path

if __package__:
    from . import meeko_offline as prep
else:
    import meeko_offline as prep


MAX_MEMBERS = 32
MAX_CANDIDATES = 128
MAX_ATOMS = {"receptor": 50_000, "ligand": 1024}
MAX_ATOM_ROWS = 250_000
MAX_SNAPSHOT = 64 << 20
MAX_FDMOL = 16 << 20
MAX_PDBQT = 8 << 20
MAX_JSON = 1 << 20
MAX_BRANCHES = 64
MAX_EXCLUSIONS = 2_000_000
MAX_SOURCE_ATOMS = 256
EMBED_ITERATIONS = 50
MMFF_ITERATIONS = 200
SEED_MAX = (1 << 31) - 1
FIXED_TOLERANCE = 0.001000001
BOND_TOLERANCE = 0.15
ROUNDING_EPSILON = 1e-9
MAX_RMSD_MAPPINGS = 32
# Match O19 fd-chem covalent sanity checks on PDBQT coordinates (angstroms).
COVALENT_RADIUS = {
    "H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "P": 1.07,
    "S": 1.05, "Cl": 1.02, "Br": 1.20, "I": 1.39, "Si": 1.11, "At": 1.50,
    "Mg": 1.41, "Mn": 1.39, "Zn": 1.22, "Ca": 1.76, "Fe": 1.32,
}
ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}\Z")
POLICY = (
    "preparation_tool", "preparation_version", "preparation_options",
    "typing_policy", "hydrogen_policy", "bond_source",
)
ELEMENT = dict.fromkeys("C A N O P S H F I NA OA SA HD Mg Mn Zn Ca Fe Cl Br Si At".split())
ELEMENT.update(A="C", NA="N", OA="O", SA="S", HD="H")
ELEMENT = {name: element or name for name, element in ELEMENT.items()}
SIDE_CHAIN = {
    "ALA": "CB", "ARG": "CB CG CD NE CZ NH1 NH2", "ASN": "CB CG OD1 ND2",
    "ASP": "CB CG OD1 OD2", "CYS": "CB SG", "GLN": "CB CG CD OE1 NE2",
    "GLU": "CB CG CD OE1 OE2", "HIS": "CB CG ND1 CD2 CE1 NE2",
    "ILE": "CB CG1 CG2 CD1", "LEU": "CB CG CD1 CD2", "LYS": "CB CG CD CE NZ",
    "MET": "CB CG SD CE", "PHE": "CB CG CD1 CD2 CE1 CE2 CZ", "PRO": "CB CG CD",
    "SER": "CB OG", "THR": "CB OG1 CG2", "TRP": "CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2",
    "TYR": "CB CG CD1 CD2 CE1 CE2 CZ OH", "VAL": "CB CG1 CG2",
}
CELL_OFFSETS = tuple(product((-1, 0, 1), repeat=3))


@dataclass(frozen=True)
class Atom:
    label: str
    ad_type: str
    charge: float
    xyz: tuple

    @property
    def element(self):
        return ELEMENT[self.ad_type]


@dataclass(frozen=True)
class Prepared:
    manifest: bytes
    pdbqt: bytes
    headers: dict
    atoms: dict
    metadata: dict
    bonds: dict
    root: frozenset
    branches: dict
    torsdof: int | None
    remarks: tuple
    smiles: str | None
    source_maps: dict
    stereo_centers: frozenset


@dataclass(frozen=True)
class Member:
    name: str
    prepared: Prepared
    mapping: dict
    generator: str = "external-prepared"
    energy: float | None = None
    seed: int | None = None
    map_sha256: str | None = None


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_file(path, limit):
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    descriptor = os.open(path, flags)
    with os.fdopen(descriptor, "rb") as stream:
        require(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), f"{path}: expected a regular file")
        data = stream.read(limit + 1)
    require(0 < len(data) <= limit, f"{path}: empty file or exceeds the byte budget ({limit})")
    return data


def json_object(data):
    def unique(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), "duplicate JSON object key")
        return result

    def invalid(value):
        raise ValueError(f"invalid JSON constant {value!r}")

    obj = json.loads(data, object_pairs_hook=unique, parse_constant=invalid)
    require(isinstance(obj, dict), "expected a JSON object")
    return obj


def text_lines(data):
    for raw in io.BytesIO(data):
        line = raw.removesuffix(b"\n")
        require(len(line) <= 4096, "snapshot line exceeds 4096 bytes")
        if raw.endswith(b"\n"):
            line = line.removesuffix(b"\r")
        require(all(32 <= char <= 126 for char in line), "invalid snapshot text or control character")
        yield line.decode("ascii")


def serial(value):
    require(re.fullmatch(r"[0-9]{1,10}", value) is not None, f"invalid serial {value!r}")
    number = int(value)
    require(number <= 0xffffffff, f"invalid serial {value!r}")
    return number


def finite(value):
    require("_" not in value, f"invalid number {value!r}")
    parsed = float(value)
    require(math.isfinite(parsed), f"nonfinite number {value!r}")
    return parsed


def edge(a, b):
    return (min(a, b), max(a, b))


def fdmol_fields(data, role):
    headers, metadata, bonds = {}, {}, {}
    for raw in text_lines(data):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split(maxsplit=1)
        key = fields[0]
        value = fields[1] if len(fields) == 2 else ""
        require(headers or (key, value) == ("schema_version", "fdmol-v1"), "expected fdmol-v1")
        if key == "atom":
            atom, *tokens = value.split()
            number = serial(atom)
            require(tokens and number not in metadata and len(metadata) < MAX_ATOMS[role],
                    "invalid, duplicate or excessive fdmol atom annotations")
            info = {}
            for token in tokens:
                field, _, raw_value = token.partition("=")
                require(field not in info and re.fullmatch(r"[+-]?[0-9]+", raw_value),
                        f"invalid fdmol atom annotation {token!r}")
                number_value = int(raw_value)
                if field == "retained_parent":
                    number_value = serial(raw_value)
                elif field == "formal_charge":
                    require(-128 <= number_value <= 127, "formal charge outside i8 range")
                elif field == "isotope":
                    require(0 < number_value <= 65535, "isotope outside positive u16 range")
                else:
                    raise ValueError(f"unknown atom annotation {field!r}")
                info[field] = number_value
            metadata[number] = info
        elif key == "bond":
            a, b, order, aromatic_flag, rotatable_flag = value.split()
            pair = edge(serial(a), serial(b))
            require(
                pair[0] != pair[1] and pair not in bonds
                and len(bonds) < MAX_ATOMS[role] * 4
                and order in {"single", "double", "triple", "aromatic"}
                and aromatic_flag in {"aromatic=true", "aromatic=false"}
                and rotatable_flag in {"rotatable=true", "rotatable=false"},
                "invalid or duplicate fdmol bond",
            )
            aromatic = aromatic_flag == "aromatic=true"
            rotatable = rotatable_flag == "rotatable=true"
            require(order != "aromatic" or aromatic, "aromatic bond missing aromatic flag")
            require(not rotatable or (order == "single" and not aromatic and role == "ligand"),
                    "invalid rotatable bond")
            bonds[pair] = (order, aromatic, rotatable)
        else:
            require(key not in headers, f"duplicate fdmol header {key!r}")
            headers[key] = value

    expected = {
        "schema_version": "fdmol-v1", "role": role, "coordinate_unit": "angstrom",
        "charge_unit": "elementary_charge", "bond_source": "authoritative-graph",
        "typing_policy": "vina-xs-bb64e5e-v1",
    }
    for key, value in expected.items():
        require(headers.get(key) == value, f"expected fdmol {key} {value}")
    require(headers.get("hydrogen_policy") in {"explicit-all", "united-nonpolar-polar-retained"},
            "fdmol requires a declared hydrogen policy")
    for key in ("molecule_id", "pdbqt", "preparation_tool", "preparation_version"):
        require(headers.get(key), f"missing or empty fdmol {key}")
    require("preparation_options" in headers, "missing fdmol preparation_options")
    require(headers.keys() <= set(expected) | set(POLICY) | {"molecule_id", "pdbqt", "input_sha256"},
            "unknown fdmol header")
    return headers, metadata, bonds


def pdbqt_fields(data, role):
    atoms, root, branches, remarks, stack = {}, set(), {}, [], []
    root_state, torsdof, remark_bytes = "unseen", None, 0
    for line in text_lines(data):
        fields = line.split()
        if not fields:
            continue
        kind, *rest = fields
        if kind == "REMARK":
            remark_bytes += len(line)
            require(len(remarks) < 16_384 and remark_bytes <= MAX_JSON, "too many PDBQT remark records")
            remarks.append(line)
            continue
        require(torsdof is None, "PDBQT record after TORSDOF")
        if kind in {"ATOM", "HETATM"}:
            require(len(line) >= 78 and line[:6] in {"ATOM  ", "HETATM"}
                    and line[12:16].strip() and line[76] == " ", "malformed PDBQT atom record")
            number = serial(line[6:11].strip())
            require(number not in atoms and len(atoms) < MAX_ATOMS[role],
                    "duplicate serial or atom count limit exceeded")
            ad_type = line[77:].strip()
            require(ad_type in ELEMENT, f"unsupported prepared AD type {ad_type!r}")
            point = tuple(finite(line[i:i + 8].strip()) for i in (30, 38, 46))
            require(max(map(abs, point)) <= 1e6, "coordinates outside builder range")
            label = line[:6] + line[12:27]
            atoms[number] = Atom(label, ad_type, finite(line[68:76].strip()), point)
            if role == "receptor":
                require(line[16] == " ", "unresolved receptor alternate location")
            elif stack:
                branches[stack[-1]][1].add(number)
            else:
                require(root_state == "open", "ligand atom outside a PDBQT block")
                root.add(number)
        elif role == "receptor":
            require(kind == "TER", f"unsupported receptor PDBQT record {kind!r}")
        elif kind == "ROOT":
            require(not rest and root_state == "unseen", "invalid ROOT")
            root_state = "open"
        elif kind == "ENDROOT":
            require(not rest and root_state == "open" and root, "invalid ENDROOT")
            root_state = "closed"
        elif kind == "BRANCH":
            require(len(rest) == 2 and root_state == "closed" and len(branches) < MAX_BRANCHES,
                    "invalid BRANCH or branch count limit exceeded")
            a, b = map(serial, rest)
            parent = stack[-1] if stack else None
            siblings = branches[parent][1] if parent else root
            require(a in siblings and b not in atoms and (a, b) not in branches, "invalid BRANCH axis")
            branches[a, b] = (parent, set())
            stack.append((a, b))
        elif kind == "ENDBRANCH":
            axis = tuple(map(serial, rest))
            require(stack and stack[-1] == axis and axis[1] in branches[axis][1], "invalid ENDBRANCH")
            stack.pop()
        elif kind == "TORSDOF":
            require(len(rest) == 1 and not stack and root_state == "closed", "invalid TORSDOF")
            torsdof = serial(rest[0])
        else:
            raise ValueError(f"unsupported ligand PDBQT record {kind!r}")
    require(atoms and (role == "receptor" or torsdof is not None), "empty or incomplete PDBQT")
    require(any(atom.element != "H" for atom in atoms.values()), "no prepared heavy atoms")
    return atoms, frozenset(root), branches, torsdof, tuple(remarks)


def adjacent(atoms, bonds):
    graph = {number: set() for number in atoms}
    for a, b in bonds:
        require(a in graph and b in graph, "bond references an unknown prepared serial")
        graph[a].add(b)
        graph[b].add(a)
        require(len(graph[a]) <= 16 and len(graph[b]) <= 16, "prepared atom degree exceeds builder limit")
    return graph


def component(graph, start, removed=None):
    seen, pending = {start}, [start]
    while pending:
        current = pending.pop()
        for other in graph[current] - seen:
            if edge(current, other) != removed:
                seen.add(other)
                pending.append(other)
    return seen


def source_identity(prepared, graph):
    smiles_text = None
    seen = {"SMILES IDX": ({}, set()), "INDEX MAP": ({}, set()), "H PARENT": ({}, set())}
    for line in prepared.remarks:
        _, *fields = line.split()
        kind = " ".join(fields[:2])
        if prepared.headers["role"] == "ligand" and fields[:1] == ["SMILES"] and kind != "SMILES IDX":
            require(len(fields) == 2 and smiles_text is None and "|" not in fields[1],
                    "expected a single plain Meeko SMILES declaration")
            smiles_text = fields[1]
            require(not re.search(r"@(?:TH|AL|SP|TB|OH|[0-9])", smiles_text),
                    "extended Meeko SMILES stereo classes are unsupported")
            continue
        if kind not in seen:
            continue
        values = fields[2:]
        require(values and len(values) % 2 == 0, f"Meeko {kind} requires index pairs")
        by_atom, source_ids = seen[kind]
        for raw_index, raw_atom in zip(values[::2], values[1::2]):
            index, number = serial(raw_index), serial(raw_atom)
            require(index and number and number in graph and number not in by_atom
                    and (kind == "H PARENT" or index not in source_ids), f"invalid Meeko {kind} map")
            by_atom[number] = index
            source_ids.add(index)
    centers = set()
    if declares_stereo(smiles_text):
        ids = seen["SMILES IDX"][0]
        require(ids.keys() | seen["H PARENT"][0].keys() == prepared.atoms.keys(),
                "stereo-bearing SMILES requires a complete SMILES IDX and H PARENT map")
        # Bind atom tokens and declared centers. Full SMILES connectivity and
        # chemical interpretation belong to the Rust importer and upstream preparer.
        by_source = {source: j for j, source in ids.items()}
        offset = count = 0
        while offset < len(smiles_text):
            token = STEREO_SMILES_TOKEN.match(smiles_text, offset)
            require(token, "unsupported plain Meeko stereo SMILES token")
            offset = token.end()
            symbol = token[1] or token[3]
            if symbol:
                count += 1
                j = by_source.get(count)
                require(j is not None and prepared.atoms[j].element == symbol.capitalize(),
                        "stereo SMILES IDX has missing or mismatched source element")
                if token[2]:
                    require(3 <= len(graph[j]) <= 4, "indeterminate declared tetrahedral center")
                    centers.add(j)
        require(count == len(ids), "stereo SMILES IDX has excess source atoms")
    for hydrogen, source in seen["H PARENT"][0].items():
        require(prepared.atoms[hydrogen].element == "H", "Meeko H PARENT names a non-hydrogen")
        (parent,) = graph[hydrogen]
        smiles, sources = seen["SMILES IDX"]
        require(hydrogen not in smiles, "Meeko hydrogen appears in SMILES IDX")
        require(smiles.get(parent, source) == source
                and (source not in sources or parent in smiles), "Meeko H PARENT conflicts with SMILES IDX")
        smiles[parent] = source
        sources.add(source)
    return smiles_text, {kind: table for kind, (table, _) in seen.items() if table}, frozenset(centers)


STEREO_SMILES_TOKEN = re.compile(
    r"\[\d*([A-Z][a-z]?|[cnops])(@@?)?(?:H\d*)?(?:[+-]+\d*)?(?::\d+)?\]"
    r"|(Cl|Br|[CNOPSFIcnops])|%\d{2}|[\d()=#:/\\-]"
)


def declares_stereo(smiles):
    return bool(smiles and any(c in smiles for c in "@/\\"))


def check_graph(prepared):
    atoms, metadata, bonds = prepared.atoms, prepared.metadata, prepared.bonds
    require(metadata.keys() <= atoms.keys(), "atom annotations reference unknown prepared serials")
    graph = adjacent(atoms, bonds)
    for number, atom in atoms.items():
        parent = metadata.get(number, {}).get("retained_parent")
        if atom.element == "H":
            require(len(graph[number]) == 1, "hydrogen needs one covalent parent")
            (actual,) = graph[number]
            require(atoms[actual].element != "H" and (parent is None or parent == actual),
                    "invalid retained hydrogen parent")
            require(prepared.headers["hydrogen_policy"] != "united-nonpolar-polar-retained"
                    or atoms[actual].element != "C", "carbon-bound H violates the hydrogen policy")
        else:
            require(parent is None, "retained_parent names a non-hydrogen")
    require({edge(a, b) for a, b in prepared.branches}
            == {pair for pair, flags in bonds.items() if flags[2]}, "BRANCH/rotatable bond mismatch")
    if prepared.torsdof is not None:
        require(any(atoms[i].element != "H" for i in prepared.root), "ligand ROOT has no heavy atom")
        require(component(graph, next(iter(atoms))) == atoms.keys(), "ligand covalent graph is disconnected")
    subtrees = {}
    for axis, (parent, direct) in reversed(list(prepared.branches.items())):
        a, b = axis
        require(atoms[a].element != "H" and atoms[b].element != "H"
                and math.dist(atoms[a].xyz, atoms[b].xyz) > 1e-6, "invalid ligand torsion axis")
        moving = subtrees.setdefault(axis, set())
        moving.update(direct)
        require(component(graph, b, edge(a, b)) == moving, "cyclic torsion or incorrect BRANCH subtree")
        if parent:
            subtrees.setdefault(parent, set()).update(moving)
    return graph


def read_prepared(path, role, remaining):
    path = Path(path)
    manifest = read_file(path, min(MAX_FDMOL, remaining))
    headers, metadata, bonds = fdmol_fields(manifest, role)
    relative = headers["pdbqt"]
    require(all(part not in {"", ".", ".."} for part in relative.split("/")),
            "fdmol PDBQT path must be a clean relative path")
    root = path.parent.resolve()
    pdbqt_path = root / relative
    require(pdbqt_path.resolve() == pdbqt_path, "fdmol PDBQT path may not traverse a symlink")
    pdbqt = read_file(pdbqt_path, min(MAX_PDBQT, remaining - len(manifest)))
    digest = prep.sha256(pdbqt)
    require(headers.get("input_sha256", digest) == digest, "fdmol PDBQT digest mismatch")
    atoms, root_atoms, branches, torsdof, remarks = pdbqt_fields(pdbqt, role)
    prepared = Prepared(manifest, pdbqt, headers, atoms, metadata, bonds,
                        root_atoms, branches, torsdof, remarks, None, {}, frozenset())
    smiles, source_maps, centers = source_identity(prepared, check_graph(prepared))
    return replace(prepared, smiles=smiles, source_maps=source_maps, stereo_centers=centers)


def explicit_map(data, reference, prepared):
    obj = json_object(data)
    require(all(type(value) is int for value in obj.values()), "atom map values must be integer serials")
    result = {serial(key): value for key, value in obj.items()}
    require(len(result) == len(obj) and result.keys() == reference.atoms.keys()
            and len(result) == len(prepared.atoms)
            and set(result.values()) == prepared.atoms.keys(), "atom map must be a complete bijection")
    return result


def verify_source_maps(inputs):
    # Retain both directions across *all* inputs, including records absent
    # from the reference and inputs later rejected by the diversity filters.
    by_canonical, by_source = {}, {}
    reference = inputs[0].prepared
    labels = Counter(atom.label for atom in reference.atoms.values())
    for member in inputs:
        prepared = member.prepared
        different_text = prepared.smiles != reference.smiles
        if different_text:
            require(not (declares_stereo(prepared.smiles) or declares_stereo(reference.smiles)),
                    f"member {member.name}: Meeko stereo declaration differs")
        inverse = {j: i for i, j in member.mapping.items()}
        for kind, table in prepared.source_maps.items():
            # Input index numbers are independent of SMILES token numbers.
            namespace = (kind, "input", prepared.headers["molecule_id"])
            if kind != "INDEX MAP" and prepared.smiles:
                namespace = (kind, "smiles", prepared.smiles)
            for j, source in table.items():
                i = inverse[j]
                require(by_canonical.setdefault((namespace, i), source) == source
                        and (kind == "H PARENT" or by_source.setdefault((namespace, source), i) == i),
                        f"member {member.name}: conflicting Meeko {kind} for canonical a{i}")
        if member is inputs[0] or member.map_sha256 or member.seed is not None:
            continue
        implicit = (not different_text and prepared.headers["molecule_id"] == reference.headers["molecule_id"]
                    and reference.source_maps.keys() == prepared.source_maps.keys())
        for kind, table in reference.source_maps.items():
            mapped = prepared.source_maps.get(kind, {})
            implicit = implicit and table.keys() == {inverse[j] for j in mapped}
            if kind != "INDEX MAP" and not prepared.smiles:
                implicit = False
        indexed = reference.source_maps.get("SMILES IDX", {}).keys() | reference.source_maps.get("INDEX MAP", {}).keys()
        require(implicit and all(labels[a.label] == 1 or i in indexed for i, a in reference.atoms.items()),
                f"member {member.name}: ambiguous source correspondence; provide --atom-map")


def verify_identity(reference, member, role, mobile):
    prepared, mapping = member.prepared, member.mapping
    inverse = {number: canonical for canonical, number in mapping.items()}
    require(all(reference.headers[key] == prepared.headers[key] for key in POLICY),
            "preparation, typing, hydrogen or graph policy differs")
    for canonical, number in mapping.items():
        a, b = reference.atoms[canonical], prepared.atoms[number]
        meta = prepared.metadata.get(number, {}).copy()
        if "retained_parent" in meta:
            meta["retained_parent"] = inverse[meta["retained_parent"]]
        require((a.ad_type, a.charge, reference.metadata.get(canonical, {}))
                == (b.ad_type, b.charge, meta), f"canonical atom a{canonical} has different chemistry")
        if role == "receptor":
            require(a.label == b.label, f"canonical receptor atom a{canonical} changed atom/residue identity")
            require(canonical in mobile or math.dist(a.xyz, b.xyz) <= FIXED_TOLERANCE,
                    f"fixed receptor atom a{canonical} moved")
    require(reference.bonds == {edge(inverse[a], inverse[b]): flags
                                for (a, b), flags in prepared.bonds.items()}, "canonical graph differs")
    require(reference.torsdof == prepared.torsdof
            and reference.root == {inverse[i] for i in prepared.root}, "ligand ROOT or TORSDOF differs")
    remap_axis = lambda pair: tuple(inverse[i] for i in pair)
    branches = {remap_axis(axis): (remap_axis(parent) if parent else None, {inverse[i] for i in direct})
                for axis, (parent, direct) in prepared.branches.items()}
    require(reference.branches == branches, "canonical BRANCH topology differs")


def check_mobile(reference, graph, mobile):
    atoms = reference.atoms
    require(mobile <= atoms.keys(), "--mobile names an unknown reference serial")
    if not mobile:
        return

    def residue(i):
        return atoms[i].label[11:21]

    def is_side_chain(i):
        atom = atoms[i]
        name = atom.label[6:10].strip()
        return (atom.label[:6].strip() == "ATOM" and atom.element in {"C", "N", "O", "S"}
                and name.startswith(atom.element) and name in SIDE_CHAIN.get(residue(i)[:3].strip(), "").split())

    pending = [i for i, atom in atoms.items() if atom.element == "C"
               and atom.label[:6].strip() == "ATOM" and atom.label[6:10].strip() == "CA"]
    anchored = set()
    while pending:
        i = pending.pop()
        for j in graph[i] - anchored:
            if residue(i) == residue(j) and is_side_chain(j):
                anchored.add(j)
                pending.append(j)
    for i in mobile:
        parent = i
        if atoms[i].element == "H":
            (parent,) = graph[i]
        require(atoms[i].label[:6].strip() == "ATOM" and parent in anchored
                and all(residue(j) == residue(parent) for j in graph[parent]),
                f"mobile atom a{i} is not in an anchored standard amino-acid side chain")


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    x, y, z = a
    u, v, w = b
    return y * w - z * v, z * u - x * w, x * v - y * u


def unit(v):
    length = math.hypot(*v)
    require(length > 1e-6, "degenerate bond or local geometry")
    return tuple(x / length for x in v)


def angle(a, b):
    return math.atan2(math.hypot(*cross(a, b)), dot(a, b))


def stereo_labels(reference, graph):
    # O19 considers identical terminal atoms, or substituents whose remaining
    # neighbors are identical terminal atoms, equivalent for local stereo.
    def label(i):
        info = reference.metadata.get(i, {})
        return reference.atoms[i].element, info.get("isotope"), info.get("formal_charge")

    def signature(i, j):
        bond = reference.bonds[edge(i, j)][:2]
        children = graph[j] - {i}
        if not children:
            return bond, label(j), ()
        if len(children) <= 3 and all(len(graph[k]) == 1 for k in children):
            child = {(reference.bonds[edge(j, k)][:2], label(k)) for k in children}
            if len(child) == 1:
                return bond, label(j), (len(children), child.pop())
        return j  # Unproven equivalence: keep this neighbor distinct.

    return {i: {j: signature(i, j) for j in neighbors} for i, neighbors in graph.items()}


def check_center(reference, graph, labels, i, neighbors, left, right):
    declared = i in reference.stereo_centers
    if len(neighbors) < 3 or (not declared and len(set(labels[i].values())) < len(neighbors)):
        return
    atoms, bonds = reference.atoms, reference.bonds
    element = atoms[i].element
    single = all(bonds[edge(i, j)][:2] == ("single", False) for j in neighbors)
    if declared or (element in {"C", "N"} and single):
        if not declared and element == "N" and len(neighbors) == 3:
            a, b, c = neighbors
            planar = all(abs(dot(cross(v[a], v[b]), v[c])) <= 0.25 for v in (left, right))
            if planar and any(atoms[j].element == "C" and any(
                atoms[k].element in {"O", "S", "N"} and bonds[edge(j, k)][:2] == ("double", False)
                for k in graph[j]) for j in neighbors):
                return
    elif element not in {"O", "P", "S", "Si"}:
        return

    def sense(v):
        volumes = [dot(cross(v[a], v[b]), v[c]) for a, b, c in combinations(neighbors, 3)]
        first = volumes[0]
        if len(neighbors) <= 4:
            # The four faces of a tetrahedron must surround the center.
            if all(value * (1 if first > 0 else -1) * (-1)**n > 1e-3
                   for n, value in enumerate(volumes)):
                return first > 0
        elif element != "C" and len(neighbors) <= 6:
            if all(dot(v[a], v[b]) < 1 - 1e-6 for a, b in combinations(neighbors, 2)):
                return next((vol > 0 for vol in volumes if abs(vol) > 1e-3), None)
        return None

    original = sense(left)
    require(original is not None and original == sense(right), f"local stereochemistry changed at a{i}")


def check_double_bonds(reference, graph, labels, before, after):
    doubles = defaultdict(list)
    for (a, b), flags in reference.bonds.items():
        if flags[:2] == ("double", False):
            doubles[a].append(b)
            doubles[b].append(a)
    require(all(len(n) <= 2 for n in doubles.values()), "branched double bonds are unsupported")
    for a, adjacent in doubles.items():
        if len(adjacent) != 1:
            continue
        chain = [a, adjacent[0]]
        while len(doubles[chain[-1]]) == 2:
            p, q = doubles[chain[-1]]
            chain.append(p if p != chain[-2] else q)
        b = chain[-1]
        if a > b:
            continue
        flanks = [sorted(graph[i] - {j}, key=lambda k: f"a{k}")
                  for i, j in ((a, chain[1]), (b, chain[-2]))]
        if any(not ns or len({labels[i][j] for j in ns}) != len(ns)
               for i, ns in zip((a, b), flanks)):
            continue

        def relation(coords):
            axis = unit(sub(coords[b], coords[a]))
            if any(dot(unit(sub(coords[k], coords[j])), axis) <= 0.9 for j, k in zip(chain, chain[1:])):
                return None
            first = []
            for center, flank in zip((a, b), flanks):
                projections = [unit(cross(axis, unit(sub(coords[j], coords[center])))) for j in flank]
                if len(flank) > 2 or (len(flank) == 2 and dot(*projections) >= -0.5):
                    return None
                first.append(projections[0])
            cosine = dot(*first)
            if len(chain) == 2:
                return cosine > 0 if abs(cosine) >= math.cos(math.radians(30)) - ROUNDING_EPSILON else None
            if len(chain) % 2 == 0:
                return cosine > 0 if abs(cosine) > 0.5 else None
            return dot(axis, cross(*first)) > 0 if abs(cosine) < 0.5 else None

        old = relation(before)
        require(old is not None and old == relation(after) and all(len(graph[j]) == 2 for j in chain[1:-1]),
                f"double-bond stereochemistry changed or indeterminate at a{a}-a{b}")


def check_geometry(reference, graph, labels, before, after, active):
    """Apply local O19 geometry tolerances in the published canonical mapping."""
    atoms = reference.atoms
    receptor = reference.headers["role"] == "receptor"
    for i, neighbors in graph.items():
        nearby = sorted(neighbors, key=lambda j: f"a{j}")
        # Fixed receptor geometry still carries stereo, but needs no covalent
        # sanity checks unless a mobile atom is involved in the bond or angle.
        local = i in active or not active.isdisjoint(neighbors)
        if not local and len(neighbors) < 3:
            continue
        left = {j: unit(sub(before[j], before[i])) for j in nearby}
        right = {j: unit(sub(after[j], after[i])) for j in nearby}
        check_center(reference, graph, labels, i, nearby, left, right)
        if not local:
            continue
        same_residue = [j for j in nearby if not receptor or atoms[i].label[11:21] == atoms[j].label[11:21]]
        for j in same_residue:
            if i >= j or (i not in active and j not in active):
                continue
            old, new = math.dist(before[i], before[j]), math.dist(after[i], after[j])
            order, aromatic, _ = reference.bonds[edge(i, j)]
            a, b = atoms[i].element, atoms[j].element
            shortening = {"single": 0.10 if aromatic else 0, "aromatic": 0.10, "double": 0.17, "triple": 0.30}[order]
            ideal = COVALENT_RADIUS[a] + COVALENT_RADIUS[b] - shortening
            if receptor:
                plausible = {a, b} <= {"H", "C", "N", "O", "S"} and order != "triple" and abs(new - ideal) <= 0.20
            else:
                plausible = new >= 0.5 and abs(new - ideal) <= 0.55 + ROUNDING_EPSILON
            require(plausible and abs(old - new) <= BOND_TOLERANCE + ROUNDING_EPSILON,
                    f"invalid bond length at a{i}-a{j} ({new:.3f} angstrom)")
        for a, b in combinations(same_residue, 2):
            if i in active or a in active or b in active:
                old = math.degrees(angle(left[a], left[b]))
                new = math.degrees(angle(right[a], right[b]))
                plausible = 75 <= new <= 150 if receptor else new >= 30
                require(plausible and abs(old - new) <= 15 + ROUNDING_EPSILON,
                        f"invalid bond angle at a{a}-a{i}-a{b} ({new:.3f} degrees)")
    check_double_bonds(reference, graph, labels, before, after)


def clash(points, heavy, graph, active, distance):
    """First heavy-atom pair within the cutoff, excluding 1–2 and 1–3 pairs."""
    if not active:
        return None
    cells = {}
    locations = {}
    for i in heavy:
        cell = tuple(math.floor(x / distance) for x in points[i])
        cells.setdefault(cell, []).append(i)
        locations[i] = cell
    for i in heavy:
        if i not in active:
            continue
        point = points[i]
        x, y, z = locations[i]
        blocked = graph[i].union(*(graph[j] for j in graph[i]))
        for dx, dy, dz in CELL_OFFSETS:
            nearby = cells.get((x + dx, y + dy, z + dz), ())
            for j in nearby:
                if i != j and j not in blocked and math.dist(point, points[j]) < distance:
                    return [i, j]
    return None


def largest_eigenvalue(matrix):
    """Jacobi rotations on the symmetric 4x4 quaternion fit matrix."""
    for _ in range(64):
        p, q = max(combinations(range(4), 2), key=lambda ij: abs(matrix[ij[0]][ij[1]]))
        off = matrix[p][q]
        if abs(off) <= 1e-14:
            break
        a, b = matrix[p][p], matrix[q][q]
        tau = (b - a) / (2 * off)
        t = math.copysign(1, tau) / (abs(tau) + math.hypot(1, tau))
        c = 1 / math.hypot(1, t)
        s = t * c
        matrix[p][p], matrix[q][q] = a - t * off, b + t * off
        matrix[p][q] = matrix[q][p] = 0.0
        for k in range(4):
            if k != p and k != q:
                u, v = matrix[k][p], matrix[k][q]
                matrix[k][p] = matrix[p][k] = c * u - s * v
                matrix[k][q] = matrix[q][k] = s * u + c * v
    return max(matrix[i][i] for i in range(4))


def rmsd(left, right, align):
    if left == right:
        return 0.0
    if not align:
        return math.sqrt(math.fsum(math.dist(a, b)**2 for a, b in zip(left, right)) / len(left))
    # Horn's unit quaternion fit gives a proper rotation (no reflections).
    def center(points):
        midpoint = tuple(math.fsum(axis) / len(points) for axis in zip(*points))
        return [sub(point, midpoint) for point in points]

    a, b = center(left), center(right)
    x, y, z = zip(*a)
    u, v, w = zip(*b)
    xx, xy, xz = (dot(x, axis) for axis in (u, v, w))
    yx, yy, yz = (dot(y, axis) for axis in (u, v, w))
    zx, zy, zz = (dot(z, axis) for axis in (u, v, w))
    fit = largest_eigenvalue([
        [xx + yy + zz, yz - zy, zx - xz, xy - yx],
        [yz - zy, xx - yy - zz, xy + yx, zx + xz],
        [zx - xz, xy + yx, -xx + yy - zz, yz + zy],
        [xy - yx, zx + xz, yz + zy, -xx - yy + zz],
    ])
    norm = math.fsum(dot(point, point) for point in a + b)
    return math.sqrt(max(0.0, norm - 2 * fit) / len(a))


def energy_policy(args, ids):
    rows = {}
    for name, value in args.energy:
        require(name in ids and name not in rows, f"unknown or duplicate energy member {name!r}")
        rows[name] = finite(value)
    label = args.energy_label
    if rows or label:
        require(not args.etkdg and rows.keys() == ids and label,
                "supplied energies require one energy for every input member and --energy-label MODEL UNIT REFERENCE")
        require(all(ID.fullmatch(token) for token in label), "invalid energy model, unit or reference ID")
        return dict(zip(("model", "unit", "reference"), label)), rows
    if args.etkdg:
        return {"model": "MMFF94", "unit": "kcal-per-mol", "reference": "same-state-absolute"}, rows
    require(args.energy_window is None, "--energy-window requires comparable energies")
    return None, rows


def charge_and_isotope(atom):
    isotope = atom.GetIsotope()
    info = {"formal_charge": atom.GetFormalCharge()}
    if isotope:
        info["isotope"] = isotope
    return info


def load_generator():
    try:
        prep.load_backend()
    except (ImportError, ValueError) as exc:
        if isinstance(exc, PackageNotFoundError):
            detail = f"missing {exc.name}"
        else:
            detail = str(exc)
        pins = ", ".join(f"{key}=={value}" for key, value in prep.PINNED.items())
        raise ValueError(f"ETKDGv3 requires pinned {pins}: {detail}") from exc


def verified_source(reference, args):
    prepared = reference.prepared
    source = read_file(args.source_sdf, MAX_JSON)
    raw_provenance = read_file(args.preparation_json, MAX_JSON)
    provenance = json_object(raw_provenance)
    details = provenance["details"]
    reference_hash = prep.sha256(prepared.manifest)
    coordinate_hash = prep.sha256(prepared.pdbqt)
    version = " ".join(f"{key}-{value}" for key, value in prep.PINNED.items())
    require(provenance["schema"] == "fd-raw-preparation-v1" and provenance["role"] == "ligand"
            and provenance["versions"] == prep.PINNED
            and provenance["source"]["format"] == "sdf"
            and provenance["source"]["sha256"] == prep.sha256(source)
            and provenance["fdmol_sha256"] == reference_hash
            and provenance["pdbqt_sha256"] == coordinate_hash
            and provenance["policy"] == prepared.headers["preparation_options"]
            and prepared.headers["preparation_tool"] == "rdkit+meeko"
            and prepared.headers["preparation_version"] == version
            and prepared.headers["hydrogen_policy"] == "united-nonpolar-polar-retained"
            and details["geometry"] == "preserved_3d",
            "preparation.json must identify the original 3D SDF and unchanged prepared reference")
    record = details["record_index_zero_based"]
    require(type(record) is int and record >= 0, "invalid preparation record index")
    mol, _, source_atoms, smiles, charge = prep.ligand_from_input(source, "sdf", record, False, None)
    require(details["canonical_isomeric_smiles"] == smiles and details["formal_charge"] == charge,
            "prepared source chemical state differs")
    count = mol.GetNumAtoms()
    require(count <= MAX_SOURCE_ATOMS, f"ETKDGv3 supports at most {MAX_SOURCE_ATOMS} atoms after AddHs")
    require(not any(len(ring) >= 8 for ring in mol.GetRingInfo().AtomRings()), "ETKDG macrocycles are unsupported")
    require(not mol.GetStereoGroups(), "ETKDG enhanced relative stereo groups are unsupported")
    stereo_types = {"Atom_Tetrahedral", "Bond_Double"}
    require(all(str(info.type) in stereo_types for info in prep.Chem.FindPotentialStereo(mol)),
            "ETKDG source has an unsupported stereo type")
    atom_map = details["atom_map"]
    require(isinstance(atom_map, list) and len(atom_map) == count, "incomplete source atom map")
    by_index = {}
    for row in atom_map:
        index = row["backend_atom_index"]
        require(type(index) is int and 0 <= index < count and index not in by_index,
                "source backend atom map is not one-to-one")
        by_index[index] = row
    serial_of = {}
    conformer = mol.GetConformer()
    for index, row in by_index.items():
        atom = mol.GetAtomWithIdx(index)
        generated = index >= source_atoms
        source_index = row["source_atom_index"]
        require(row["element"] == atom.GetSymbol() and row["generated_hydrogen"] is generated
                and (source_index is None if generated else type(source_index) is int and source_index == index)
                and (not generated or atom.GetAtomicNum() == 1), "source atom identity does not match preparation")
        number = row["prepared_serial"]
        if number is None:
            neighbors = list(atom.GetNeighbors())
            require(atom.GetAtomicNum() == 1 and len(neighbors) == 1
                    and type(row["merged_into_serial"]) is int
                    and row["merged_into_serial"] == by_index[neighbors[0].GetIdx()]["prepared_serial"],
                    "unsupported dropped or merged source atom")
            continue
        require(type(number) is int and number in prepared.atoms and row["merged_into_serial"] is None,
                "invalid retained source atom mapping")
        target = prepared.atoms[number]
        meta = prepared.metadata.get(number, {})
        require(target.element == atom.GetSymbol()
                and {key: value for key, value in meta.items() if key != "retained_parent"}
                == charge_and_isotope(atom),
                "retained atom chemistry differs from the authoritative source")
        require(math.dist(target.xyz, tuple(conformer.GetAtomPosition(index))) <= 0.000867,
                "mapped reference coordinates do not agree with the authoritative 3D source")
        serial_of[index] = number
    for index, number in serial_of.items():
        source_index = prepared.source_maps.get("INDEX MAP", {}).get(number)
        require(source_index is None or source_index == index + 1,
                "Meeko INDEX MAP conflicts with preparation.json backend atom index")
    require(len(serial_of) == len(prepared.atoms) and set(serial_of.values()) == prepared.atoms.keys(),
            "prepared serials are not a complete bijection")
    rotatable = frozenset(frozenset(axis) for axis in prepared.branches)
    bonds, parents = prep.graph_from(mol, serial_of, rotatable)
    require(prepared.bonds == {pair: (order, order == "aromatic", rotating)
                               for pair, (order, rotating) in bonds.items()},
            "source covalent graph differs from the prepared reference")
    require(parents == {i: fields["retained_parent"] for i, fields in prepared.metadata.items()
                        if "retained_parent" in fields}, "source hydrogen mapping differs from the reference")
    return mol, serial_of, smiles, {"sdf_sha256": prep.sha256(source),
                                   "preparation_json_sha256": prep.sha256(raw_provenance),
                                   "sdf_record_zero_based": record}


def stereo_matches(mol, smiles):
    measured = prep.Chem.Mol(mol)
    prep.Chem.AssignStereochemistryFrom3D(measured, replaceExistingTags=True)
    return prep.Chem.MolToSmiles(prep.Chem.RemoveHs(measured), isomericSmiles=True) == smiles


def pos_text(point):
    require(all(math.isfinite(value) for value in point), "nonfinite generated coordinate")
    fields = [f"{value:8.3f}" for value in point]
    require(all(len(field) == 8 for field in fields), "generated coordinates exceed PDBQT fields")
    return "".join(fields)


def with_coordinates(prepared, points):
    output, atoms = [], prepared.atoms.copy()
    for raw in prepared.pdbqt.decode("ascii").splitlines(keepends=True):
        if raw.startswith(("ATOM  ", "HETATM")):
            number = serial(raw[6:11].strip())
            coords = pos_text(points[number])
            raw = raw[:30] + coords + raw[54:]
            atoms[number] = replace(atoms[number], xyz=prep.xyz(raw))
        output.append(raw)
    return replace(prepared, pdbqt="".join(output).encode("ascii"), atoms=atoms)


def conformers(reference, args):
    load_generator()
    original, serial_of, smiles, source = verified_source(reference, args)
    require(stereo_matches(original, smiles), "reference source geometry does not preserve declared stereo")
    # RDKit MMFF perception can update aromatic flags. Keep the authoritative
    # molecule separate so embedding and stereo comparison use the source state.
    reference_mmff = prep.Chem.Mol(original)
    mmff = prep.AllChem.MMFFGetMoleculeProperties(reference_mmff, mmffVariant="MMFF94")
    require(mmff is not None, "unsupported MMFF94 chemistry for the authoritative source")
    force = prep.AllChem.MMFFGetMoleculeForceField(reference_mmff, mmff)
    require(force is not None, "MMFF94 reference force field unavailable")
    reference = replace(reference, energy=finite(str(force.CalcEnergy())))
    candidates, rejected = [], {}
    total_bytes = len(reference.prepared.manifest) + len(reference.prepared.pdbqt)
    for index in range(args.etkdg):
        name = f"etkdg-{index + 1:03d}"
        require(name != reference.name, f"reference ID {name!r} is reserved by ETKDG")
        seed = ((args.seed + index) % SEED_MAX) + 1
        params = prep.AllChem.ETKDGv3()
        params.randomSeed = seed
        params.numThreads = 1
        params.maxIterations = EMBED_ITERATIONS
        params.useMacrocycleTorsions = False
        params.useMacrocycle14config = False
        mol = prep.Chem.Mol(original)
        mol.RemoveAllConformers()
        if prep.AllChem.EmbedMolecule(mol, params) < 0:
            rejected[name] = {"seed": seed, "status": "embed-failed"}
            continue
        ff = prep.AllChem.MMFFGetMoleculeForceField(mol, mmff)
        if ff is None or ff.Minimize(maxIts=MMFF_ITERATIONS) != 0:
            rejected[name] = {"seed": seed, "status": "mmff-failed"}
            continue
        energy = ff.CalcEnergy()
        if not math.isfinite(energy) or not stereo_matches(mol, smiles):
            rejected[name] = {"seed": seed, "status": "nonfinite-energy-or-stereo"}
            continue
        conformer = mol.GetConformer()
        points = {number: tuple(conformer.GetAtomPosition(i)) for i, number in serial_of.items()}
        try:
            prepared = with_coordinates(reference.prepared, points)
        except ValueError as exc:
            rejected[name] = {"seed": seed, "status": "unsupported-coordinates", "detail": str(exc)}
            continue
        # Bound the working set as well as the bundle that is eventually retained.
        total_bytes += len(prepared.manifest) + len(prepared.pdbqt)
        require(total_bytes <= MAX_SNAPSHOT and (len(candidates) + 2) * len(serial_of) <= MAX_ATOM_ROWS,
                "generated candidate snapshot budget exceeded")
        candidates.append(Member(name, prepared, reference.mapping, "rdkit-etkdgv3-mmff94", energy, seed))
    return reference, candidates, rejected, source


def diversity_orders(prepared, graph, heavy):
    """Enumerate bounded terminal-sibling automorphisms only for the RMSD fit."""
    orders = [tuple(heavy)]
    # A SMILES stereo declaration can constrain the named substituents.
    if declares_stereo(prepared.smiles):
        return orders
    groups = defaultdict(list)
    positions = {i: k for k, i in enumerate(heavy)}
    for i in heavy:
        if len(graph[i]) != 1:
            continue
        (center,) = graph[i]
        if prepared.atoms[center].element != "C" or not 2 <= len(graph[center]) <= 4:
            continue
        if any(prepared.bonds[edge(j, center)][:2] != ("single", False) for j in graph[center]):
            continue
        if prepared.bonds[edge(i, center)][2]:
            continue
        atom = prepared.atoms[i]
        signature = center, atom.ad_type, atom.charge, tuple(sorted(prepared.metadata.get(i, {}).items()))
        groups[signature].append(i)
    for siblings in groups.values():
        if len(siblings) < 2:
            continue
        old = orders.copy()
        for permutation in permutations(siblings):
            if tuple(siblings) == permutation:
                continue
            for order in old:
                changed = list(order)
                for i, j in zip(siblings, permutation):
                    changed[positions[i]] = j
                orders.append(tuple(changed))
                if len(orders) == MAX_RMSD_MAPPINGS:
                    return orders
    return orders


def select_members(reference, candidates, graph, args, outcomes):
    inputs = [reference, *candidates]
    heavy = sorted(i for i, atom in reference.prepared.atoms.items() if atom.element != "H")
    ligand = args.role == "ligand"
    active = set(graph) if ligand else set(args.mobile)
    diversity = [i for i in heavy if i in active]
    orders = diversity_orders(reference.prepared, graph, diversity) if ligand else [diversity]
    points = {member.name: {i: member.prepared.atoms[j].xyz for i, j in member.mapping.items()}
              for member in inputs}
    geom = stereo_labels(reference.prepared, graph)
    accepted = []
    for member in inputs:
        row = {
            "generator": member.generator,
            "seed": member.seed,
            "energy": member.energy,
            "input_fdmol_sha256": prep.sha256(member.prepared.manifest),
            "pdbqt_sha256": prep.sha256(member.prepared.pdbqt),
            "explicit_atom_map_sha256": member.map_sha256,
            "source_map_counts": {kind: len(table) for kind, table in member.prepared.source_maps.items()},
        }
        outcomes[member.name] = row
        if member is not reference:
            verify_identity(reference.prepared, member, args.role, active)
        try:
            check_geometry(reference.prepared, graph, geom, points[reference.name], points[member.name], active)
        except ValueError as exc:
            if member.seed is None:
                raise ValueError(f"member {member.name}: {exc}") from exc
            row.update(status="local-geometry", detail=str(exc))
            continue
        pair = clash(points[member.name], heavy, graph, active, args.clash_distance)
        if pair:
            row["clash_reference_serials"] = pair
            if member is not reference:
                row["status"] = "clash"
                continue
        accepted.append(member)

    energies = [m.energy for m in accepted if m.energy is not None
                and "clash_reference_serials" not in outcomes[m.name]]
    minimum = min(energies, default=None)
    kept = [reference]
    outcomes[reference.name]["status"] = "retained-reference"
    for member in sorted(accepted[1:], key=lambda m: (m.energy, m.name)):
        row = outcomes[member.name]
        if args.energy_window is not None and minimum is not None and member.energy - minimum > args.energy_window:
            row["status"] = "energy-window"
            continue
        coords = [points[member.name][i] for i in diversity]
        for previous in kept:
            distance = min(rmsd(coords, [points[previous.name][i] for i in order], ligand)
                           for order in orders) if coords else 0.0
            if distance < args.min_rmsd:
                row.update(status="rmsd-duplicate", near=previous.name, rmsd_angstrom=distance)
                break
        else:
            if len(kept) < args.max_members:
                row["status"] = "retained"
                kept.append(member)
            else:
                row["status"] = "member-cap"
    return kept


def rewrite_fdmol(manifest, pdbqt):
    lines = [line for line in text_lines(manifest)
             if (line.strip().split() or [""])[0] not in {"pdbqt", "input_sha256"}]
    lines += ["pdbqt molecule.pdbqt", f"input_sha256 {prep.sha256(pdbqt)}"]
    return ("\n".join(lines) + "\n").encode("ascii")


def check_bundle_size(manifest, snapshots, members, graph):
    require(len(manifest) <= MAX_FDMOL, "ensemble manifest exceeds its byte limit")
    require(len(manifest) + sum(len(data) for _, data in snapshots) <= MAX_SNAPSHOT,
            "retained ensemble exceeds its snapshot byte limit")
    require(sum(len(m.prepared.remarks) for m in members) <= 32_768
            and sum(len(line) for m in members for line in m.prepared.remarks) <= 4 * MAX_JSON,
            "retained ensemble exceeds its remark limit")
    excluded = 0
    for atom in graph:
        near = graph[atom].union(*(graph[j] for j in graph[atom]))
        far = near.union(*(graph[j] for j in near))
        excluded += sum(i > atom for i in far)
        require(excluded * len(members) <= MAX_EXCLUSIONS, "retained ensemble exceeds its bonded-exclusion limit")


def publish(out, members, reference, graph, args, policy, outcomes, source):
    csv = lambda values: ",".join(map(str, values))
    lines = [
        "fdensemble-v1", f"role={args.role}", f"state_id={args.state_id}", f"reference={reference.name}",
        f"frame={args.frame}", f"center={csv(args.center)}", f"size={csv(args.size)}",
    ]
    snapshots = []
    for member in sorted(members, key=lambda m: m.name):
        directory = Path("members") / member.name
        fdmol = rewrite_fdmol(member.prepared.manifest, member.prepared.pdbqt)
        require(len(fdmol) <= MAX_FDMOL, "rewritten fdmol exceeds its byte limit")
        lines.append(f"member {member.name} {(directory / 'molecule.fdmol').as_posix()} {member.generator}")
        lines.extend(f"atom {member.name} a{i} {number}" for i, number in sorted(member.mapping.items()))
        snapshots.extend(((directory / "molecule.fdmol", fdmol),
                          (directory / "molecule.pdbqt", member.prepared.pdbqt)))
        outcomes[member.name]["output_fdmol_sha256"] = prep.sha256(fdmol)
    lines.extend(f"mobile a{i}" for i in sorted(args.mobile))
    manifest = ("\n".join(lines) + "\n").encode("ascii")
    check_bundle_size(manifest, snapshots, members, graph)
    provenance = {
        "schema": "fd-ensemble-generation-v1",
        "ensemble_sha256": prep.sha256(manifest),
        "generator": "generate_ensemble.py/v1",
        "optional_provider": {
            "versions": prep.PINNED,
            "method": "ETKDGv3",
            "threads": 1,
            "seed": args.seed,
            "seed_rule": "1+((master_seed+zero_based_attempt)%2147483647)",
            "attempts": args.etkdg,
            "embed_max_iterations": EMBED_ITERATIONS,
            "mmff_max_iterations": MMFF_ITERATIONS,
            "source": source,
        } if source else None,
        "reference": reference.name,
        "policy": {
            "max_members": args.max_members,
            "clash_distance_angstrom": args.clash_distance,
            "clash_pairs": "near-coincidence: heavy pair strictly closer than cutoff, excluding 1-2 and 1-3; "
                           "receptor requires a mobile heavy endpoint",
            "identity": "reference serials; INDEX MAP within molecule_id, SMILES indices within the same spelling; "
                        "SMILES IDX counts include parents inferred from H PARENT",
            "validation": "prepared-graph and relative coordinate checks; source state and absolute stereo "
                          "are assigned upstream; fd-chem is the authoritative importer",
            "rmsd_distance_angstrom": args.min_rmsd,
            "rmsd_metric": "proper-rigid-aligned-heavy-bounded-terminal-swaps" if args.role == "ligand" else "receptor-frame-mobile-heavy",
            "rmsd_mapping_cap": MAX_RMSD_MAPPINGS if args.role == "ligand" else 1,
            "energy": policy,
            "energy_window": args.energy_window,
        },
        "members": dict(sorted(outcomes.items())),
    }
    with tempfile.TemporaryDirectory(prefix=".fd-ensemble-", dir=out.parent) as temp:
        stage = Path(temp)
        for path, data in snapshots:
            destination = stage / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
        (stage / "ensemble.fdensemble").write_bytes(manifest)
        (stage / "generation.json").write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n", encoding="ascii")
        prep.publish_directory(stage, out)


def run(args):
    out = prep.resolve_output_path(args.out)
    members = [args.reference, *args.member]
    ids = {name for name, _ in members}
    require(len(ids) == len(members) <= MAX_CANDIDATES and all(ID.fullmatch(i) for i in ids),
            f"expected at most {MAX_CANDIDATES} inputs with unique valid member IDs")
    require(1 <= args.max_members <= MAX_MEMBERS, f"--max-members must be 1..{MAX_MEMBERS}")
    require(0.001 <= args.min_rmsd <= 100 and 0.001 <= args.clash_distance <= 5,
            "require 0.001 <= --min-rmsd <= 100 and 0.001 <= --clash-distance <= 5")
    require(args.energy_window is None or math.isfinite(args.energy_window) and args.energy_window >= 0,
            "--energy-window must be finite and nonnegative")
    require(0 <= args.seed <= SEED_MAX, f"--seed must be 0..{SEED_MAX}")
    require(args.role == "receptor" or not args.mobile, "--mobile applies only to receptors")
    require(len(set(args.mobile)) == len(args.mobile), "duplicate --mobile serial")
    require(all(ID.fullmatch(i) for i in (args.state_id, args.frame)), "invalid state or frame ID")
    require(all(s > 0 and math.isfinite(c - s / 2) and math.isfinite(c + s / 2)
                for c, s in zip(args.center, args.size)), "invalid search box")
    if args.etkdg is not None:
        require(args.role == "ligand" and not args.member and 1 <= args.etkdg < MAX_CANDIDATES
                and args.source_sdf and args.preparation_json,
                f"--etkdg requires ligand mode, 1..{MAX_CANDIDATES - 1} attempts, --source-sdf and "
                "--preparation-json, with only the reference as input")
    else:
        require(not args.source_sdf and not args.preparation_json,
                "--source-sdf and --preparation-json require --etkdg")
    reference_id = args.reference[0]
    paths = dict(args.atom_map)
    require(len(paths) == len(args.atom_map) and paths.keys() <= ids - {reference_id},
            "each --atom-map must identify a distinct non-reference input member")
    policy, energies = energy_policy(args, ids)

    loaded = []
    remaining, count = MAX_SNAPSHOT, 0
    for name, path in members:
        try:
            prepared = read_prepared(path, args.role, remaining)
            remaining -= len(prepared.manifest) + len(prepared.pdbqt)
            count += len(prepared.atoms)
            require(count <= MAX_ATOM_ROWS, "candidate atom-record budget exceeded")
            mapping = {i: i for i in prepared.atoms}
            mapping_digest = None
            if name in paths:
                data = read_file(paths[name], MAX_JSON)
                mapping = explicit_map(data, loaded[0].prepared, prepared)
                mapping_digest = prep.sha256(data)
            elif loaded:
                first_atoms = loaded[0].prepared.atoms
                require(list(first_atoms) == list(prepared.atoms)
                        and all(atom.label == prepared.atoms[i].label for i, atom in first_atoms.items()),
                        "canonical atom order, serials or labels differ; provide --atom-map")
            loaded.append(Member(name, prepared, mapping, energy=energies.get(name), map_sha256=mapping_digest))
        except (OSError, ValueError) as exc:
            raise ValueError(f"member {name}: {exc}") from exc
    reference, *candidates = loaded
    outcomes, source = {}, None
    if args.etkdg:
        if args.energy_window is None:
            args = argparse.Namespace(**(vars(args) | {"energy_window": 20.0}))
        reference, candidates, outcomes, source = conformers(reference, args)
    verify_source_maps([reference, *candidates])
    graph = adjacent(reference.prepared.atoms, reference.prepared.bonds)
    check_mobile(reference.prepared, graph, set(args.mobile))
    kept = select_members(reference, candidates, graph, args, outcomes)
    publish(out, kept, reference, graph, args, policy, outcomes, source)
    return out / "ensemble.fdensemble", len(kept), len(outcomes)


def vector(text):
    values = tuple(finite(value) for value in text.split(","))
    require(len(values) == 3, "expected three comma-separated coordinates")
    return values


def parser():
    options = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                      allow_abbrev=False)
    options.add_argument("role", choices=("receptor", "ligand"))
    options.add_argument("--reference", required=True, nargs=2, metavar=("ID", "FDMOL"))
    options.add_argument("--member", action="append", nargs=2, default=[], metavar=("ID", "FDMOL"))
    options.add_argument("--atom-map", action="append", nargs=2, default=[], metavar=("ID", "JSON"))
    options.add_argument("--mobile", action="append", type=serial, default=[], metavar="REFERENCE_SERIAL")
    options.add_argument("--state-id", required=True)
    options.add_argument("--frame", required=True)
    options.add_argument("--center", required=True, type=vector, metavar="X,Y,Z")
    options.add_argument("--size", required=True, type=vector, metavar="X,Y,Z")
    options.add_argument("--out", required=True, metavar="NEW_DIRECTORY")
    options.add_argument("--max-members", type=int, default=8, help="retained members including reference (default 8)")
    options.add_argument("--min-rmsd", type=float, default=0.5, metavar="ANGSTROM",
                         help="minimum heavy-atom RMSD to retained members (default 0.5)")
    options.add_argument("--clash-distance", type=float, default=1.0, metavar="ANGSTROM",
                         help="flag reference or reject alternates with a heavy pair strictly below the near-coincidence "
                              "cutoff (default 1.0 A); excludes 1-2 and 1-3, receptors need a mobile endpoint")
    options.add_argument("--energy", action="append", nargs=2, default=[], metavar=("ID", "ENERGY"),
                         help="optional lower-is-better energy, required for every member when used")
    options.add_argument("--energy-label", nargs=3, metavar=("MODEL", "UNIT", "REFERENCE"),
                         help="one comparable model, unit and reference for all supplied energies")
    options.add_argument("--energy-window", type=float, metavar="ENERGY",
                         help="maximum energy above the unclashed minimum (ETKDG default 20 kcal/mol)")
    options.add_argument("--etkdg", type=int, metavar="ATTEMPTS", help="generate ligand alternates with the pinned bridge")
    options.add_argument("--source-sdf", type=Path)
    options.add_argument("--preparation-json", type=Path)
    options.add_argument("--seed", type=int, default=42, help="ETKDG master seed (default 42)")
    return options


def main():
    options = parser()
    args = options.parse_args()
    try:
        manifest, kept, examined = run(args)
    except (OSError, ValueError, RuntimeError, KeyError, IndexError, TypeError) as exc:
        options.exit(1, f"ensemble generation failed: {exc}\n")
    print(f"{manifest} ({kept} retained / {examined} inputs and attempts)")


if __name__ == "__main__":
    main()
