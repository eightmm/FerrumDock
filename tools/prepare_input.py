"""Optional, narrow local raw-input adapter for FerrumDock fdmol-v1.

Reuses the mapping and topology logic from fixtures/pdb_complexes/prepare.py.
No downloads or automatic environment installation. Not a general chemistry
toolkit, not a CLI runtime integration, and not proof of upstream score parity.
"""
import argparse
import ctypes
import errno
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path

MAX_INPUT = 32 * 1024 * 1024
PINNED = {"rdkit": "2026.9.3", "meeko": "0.8.0"}
STANDARD = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def xyz(line):
    return (float(line[30:38]), float(line[38:46]), float(line[46:54]))


def read_bounded(path):
    with Path(path).open("rb") as handle:
        data = handle.read(MAX_INPUT + 1)
    if not data or len(data) > MAX_INPUT:
        raise ValueError("empty input or input exceeds 32 MiB")
    return data


def select_receptor(data, chains, drop_hetero):
    return select_receptor_with_segments(data, chains, drop_hetero)[:3]


def select_receptor_with_segments(data, chains, drop_hetero):
    """Only a single already-selected rigid protein model; no inferred repair.

    Also returns (xyz, explicit-TER segment, (chain, resseq, icode)) for every
    selected heavy atom; unselected chains and HETATM are never parsed.
    """
    lines = data.decode("ascii").splitlines()
    models = [line for line in lines if line.startswith("MODEL ")]
    if len(models) > 1:
        raise ValueError("select one model before preparation")
    if any(line.startswith("ANISOU") and len(line) < 27 for line in lines):
        raise ValueError("truncated ANISOU record")
    selected = []
    discarded = []
    # Preserve original chain order; reject interleaved chains rather than
    # silently reordering a structure or inventing missing TER semantics.
    # Explicit source TER records after selected atoms of the current chain
    # are kept once; chain transitions and EOF still emit TER.
    encountered = set()
    previous = None
    out = []
    explicit_entries = []
    explicit_seg, seen = 0, False
    for line in lines:
        if line.startswith("TER"):
            if seen:
                explicit_seg += 1
                seen = False
            if (previous is not None and out[-1] != "TER"
                    and (len(line) < 22 or line[21] in (" ", previous))):
                out.append("TER")
            continue
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        if chains and len(line) > 21 and line[21] not in chains:
            discarded.append({"serial": line[6:11].strip(), "reason": "unselected chain"})
            continue
        if len(line) < 78:
            raise ValueError("truncated coordinate or element field")
        if line.startswith("HETATM"):
            if not drop_hetero:
                raise ValueError("HETATM requires explicit --drop-hetero or a separately prepared receptor")
            discarded.append({"serial": line[6:11].strip(), "reason": "explicit drop-hetero"})
            continue
        if line[16] != " ":
            raise ValueError("select a consistent alternate location before preparation")
        if line[17:20].strip() not in STANDARD:
            raise ValueError(f"unsupported residue {line[17:20]!r}")
        coords = xyz(line)
        if not all(math.isfinite(value) for value in coords):
            raise ValueError("nonfinite receptor coordinates")
        if not line[76:78].strip():
            raise ValueError("missing element field")
        selected.append(line)
        seen = True
        if line[76:78].strip() not in ("H", "D"):
            explicit_entries.append((coords, explicit_seg, (line[21], line[22:26].strip(), line[26].strip())))
        chain = line[21]
        if chain != previous:
            if chain in encountered:
                raise ValueError("interleaved chains are unsupported")
            if previous is not None and out[-1] != "TER":
                out.append("TER")
            encountered.add(chain)
            previous = chain
        out.append(line)
    if not selected:
        raise ValueError("no selected protein atoms")
    if chains and set(chains) != {line[21] for line in selected}:
        raise ValueError("requested chain not present among selected protein atoms")
    serials = [int(line[6:11]) for line in selected]
    if len(set(serials)) != len(serials):
        raise ValueError("duplicate selected atom serial")
    if out[-1] != "TER":
        out.append("TER")
    return out, selected, discarded, explicit_entries


def heavy_key(line):
    # Equivalent terminal O/OXT names may be exchanged by template matching.
    name = line[12:16].strip()
    if name == "OXT":
        name = "O"
    return name, line[21], line[22:27], xyz(line)


def validate_heavy_receptor(selected, text):
    expected = [l for l in selected if l[76:78].strip() not in ("H", "D")]
    actual = [l for l in pdbqt_atoms(text) if l[77:].strip() not in ("H", "HD")]
    if Counter(map(heavy_key, expected)) != Counter(map(heavy_key, actual)):
        raise ValueError("receptor heavy atoms changed or were removed by preparation")
    maps = {}
    for line in actual:
        key = heavy_key(line)
        matches = [item for item in expected if heavy_key(item) == key]
        if len(matches) != 1:
            raise ValueError("ambiguous receptor heavy-atom source mapping")
        maps[int(line[6:11])] = int(matches[0][6:11])
    return maps


def load_backend():
    global Chem, AllChem, MoleculePreparation, PDBQTWriterLegacy, Polymer, ResidueChemTemplates, ORDERS
    for package, expected in PINNED.items():
        actual = version(package)
        if actual != expected:
            raise ValueError(f"unsupported {package} {actual}; expected {expected}")
    from rdkit import Chem, __version__ as _rdkit_version
    from rdkit.Chem import AllChem
    from meeko import MoleculePreparation, PDBQTWriterLegacy, Polymer, ResidueChemTemplates
    ORDERS = {
        Chem.BondType.SINGLE: "single",
        Chem.BondType.DOUBLE: "double",
        Chem.BondType.TRIPLE: "triple",
        Chem.BondType.AROMATIC: "aromatic",
    }


def ligand_from_input(data, fmt, record, embed, seed):
    if fmt == "sdf":
        molecules = Chem.ForwardSDMolSupplier(
            io.BytesIO(data), sanitize=True, removeHs=False, strictParsing=True
        )
        selected = None
        count = 0
        wanted = 0 if record is None else record
        for i, molecule in enumerate(molecules):
            count += 1
            if i == wanted:
                selected = molecule
        if record is None and count != 1:
            raise ValueError("multi-record SDF requires explicit zero-based --record")
        if selected is None:
            raise ValueError("selected SDF record is absent or failed parsing")
        mol = selected
        record_id = wanted
    else:
        lines = [line.strip() for line in data.decode("ascii").splitlines() if line.strip()]
        if len(lines) != 1 or len(lines[0].split()) != 1 or record is not None:
            raise ValueError("SMILES input must contain exactly one SMILES without a title")
        mol = Chem.MolFromSmiles(lines[0])
        if mol is None:
            raise ValueError("invalid SMILES")
        record_id = 0
    if len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("disconnected ligand or salt; select a chemical state explicitly")
    if any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
        raise ValueError("dummy atoms are unsupported")
    if any(s.specified == Chem.StereoSpecified.Unspecified for s in Chem.FindPotentialStereo(mol)):
        raise ValueError("unassigned potential stereochemistry; select a stereoisomer explicitly")
    canonical = Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True)
    source_charge = Chem.GetFormalCharge(mol)
    count = mol.GetNumAtoms()
    source_heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
    if not source_heavy:
        raise ValueError("no heavy atoms")
    if any(a.GetIsotope() for a in mol.GetAtoms() if a.GetAtomicNum() == 1):
        raise ValueError("isotopic hydrogens need an explicit merge-preserving profile")
    if not embed:
        if mol.GetNumConformers() != 1 or not mol.GetConformer().Is3D():
            raise ValueError("3D ligand required; use --embed to create new coordinates explicitly")
        reference = [tuple(mol.GetConformer().GetAtomPosition(i)) for i in source_heavy]
        if not all(math.isfinite(v) for point in reference for v in point):
            raise ValueError("nonfinite ligand coordinates")
        mol = Chem.AddHs(mol, addCoords=True)
        for i, position in zip(source_heavy, reference):
            if math.dist(position, tuple(mol.GetConformer().GetAtomPosition(i))) > 1e-8:
                raise ValueError("heavy coordinates changed during hydrogen addition")
    else:
        mol.RemoveAllConformers()
        mol = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        params.numThreads = 1
        if AllChem.EmbedMolecule(mol, params) < 0:
            raise ValueError("ETKDG conformer generation failed")
    if Chem.GetFormalCharge(mol) != source_charge:
        raise ValueError("formal charge changed during preparation")
    if Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True) != canonical:
        raise ValueError("chemical identity changed during preparation")
    # No pH or tautomer prediction: preserve the supplied state.
    return mol, record_id, count, canonical, source_charge


def pdbqt_atoms(text):
    return [l for l in text.splitlines() if l.startswith(("ATOM", "HETATM"))]


def manifest_text(name, role, pdbqt_bytes, options, parents, bonds, metadata):
    lines = [
        "# Generated by tools/prepare_input.py; see preparation.json.",
        "schema_version fdmol-v1",
        f"molecule_id {name}",
        f"role {role}",
        f"pdbqt {role}.pdbqt",
        f"input_sha256 {sha256(pdbqt_bytes)}",
        "coordinate_unit angstrom",
        "charge_unit elementary_charge",
        "preparation_tool rdkit+meeko",
        f"preparation_version rdkit-{version('rdkit')} meeko-{version('meeko')}",
        f"preparation_options {options}",
        "typing_policy vina-xs-bb64e5e-v1",
        "hydrogen_policy united-nonpolar-polar-retained",
        "bond_source authoritative-graph",
    ]
    for serial, (formal_charge, isotope) in sorted(metadata.items()):
        fields = [f"atom {serial}", f"formal_charge={formal_charge}"]
        if isotope:
            fields.append(f"isotope={isotope}")
        if serial in parents:
            fields.append(f"retained_parent={parents[serial]}")
        lines.append(" ".join(fields))
    for serial, parent in sorted(parents.items()):
        if serial not in metadata:
            lines.append(f"atom {serial} retained_parent={parent}")
    for (a, b), (order, rotatable) in sorted(bonds.items()):
        aromatic = str(order == "aromatic").lower()
        lines.append(f"bond {a} {b} {order} aromatic={aromatic} rotatable={str(rotatable).lower()}")
    return "\n".join(lines) + "\n"


def graph_from(mol, serial_of, rotatable=frozenset()):
    """Bonds and polar-H parents among the RDKit atoms that were written."""
    bonds, parents = {}, {}
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        if a.GetIdx() in serial_of and b.GetIdx() in serial_of:
            i, j = serial_of[a.GetIdx()], serial_of[b.GetIdx()]
            bonds[tuple(sorted((i, j)))] = (ORDERS[bond.GetBondType()], frozenset((i, j)) in rotatable)
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1 and atom.GetIdx() in serial_of:
            (parent,) = atom.GetNeighbors()
            parents[serial_of[atom.GetIdx()]] = serial_of[parent.GetIdx()]
    # Every unwritten atom must be a hydrogen merged into carbon.
    for atom in mol.GetAtoms():
        if atom.GetIdx() not in serial_of:
            if atom.GetAtomicNum() != 1 or [n.GetAtomicNum() for n in atom.GetNeighbors()] != [6]:
                raise ValueError(f"unexpected atom dropped by preparation: {atom.GetSymbol()}")
    return bonds, parents


def atom_segments(pdb_lines):
    """Heavy-atom (coords, TER-segment) pairs from ATOM records."""
    seg, seen, out = 0, False, []
    for line in pdb_lines:
        if line.startswith("ATOM  "):
            seen = True
            if line[76:78].strip() not in ("H", "D"):
                out.append((xyz(line), seg))
        elif line.startswith("TER") and seen:
            seg += 1
            seen = False
    return out


def parse_ssbonds(raw_lines):
    """Declared SSBOND residue pairs as frozenset({(chain, resseq, icode), ...})."""
    pairs = set()
    for line in raw_lines:
        if not line.startswith("SSBOND") or len(line) < 35:
            continue
        sym1 = line[59:65].strip() if len(line) > 59 else ""
        sym2 = line[66:72].strip() if len(line) > 66 else ""
        if sym1 not in ("", "1555") or sym2 not in ("", "1555") or sym1 != sym2:
            continue
        first = (line[15], line[17:21].strip(), line[21].strip())
        second = (line[29], line[31:35].strip(), line[35].strip() if len(line) > 35 else "")
        if not first[1] or not second[1]:
            continue
        pairs.add(frozenset((first, second)))
    return frozenset(pairs)


def _match_monomers(entries, monomers):
    """Per monomer, the set of entry payloads matched by heavy-atom coordinates."""
    cells = {}
    for coords, *payload in entries:
        cells.setdefault(tuple(round(c / 0.01) for c in coords), []).append((coords, tuple(payload)))
    result = {}
    for key, monomer in monomers.items():
        conformer = monomer.rdkit_mol.GetConformer()
        found = set()
        for atom in monomer.rdkit_mol.GetAtoms():
            if atom.GetAtomicNum() <= 1:
                continue
            position = tuple(conformer.GetAtomPosition(atom.GetIdx()))
            base = tuple(round(c / 0.01) for c in position)
            matches = {payload for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                       for coords, payload in cells.get((base[0] + dx, base[1] + dy, base[2] + dz), ())
                       if math.dist(coords, position) <= 2e-3}
            if not matches:
                raise ValueError(f"monomer {key} heavy atom {atom.GetIdx()} not found in receptor input")
            found |= matches
        result[key] = found
    return result


def monomer_segments(pdb_lines, monomers):
    """TER segment of every monomer, matched by heavy-atom coordinates."""
    result = {}
    for key, found in _match_monomers(atom_segments(pdb_lines), monomers).items():
        if len(found) != 1:
            raise ValueError(f"monomer {key} spans multiple TER segments")
        (seg,), = found
        result[key] = seg
    return result


def monomer_explicit(explicit_entries, monomers):
    """Explicit-TER segment and (chain, resseq, icode) key of every monomer."""
    segments, residues = {}, {}
    for key, found in _match_monomers(explicit_entries, monomers).items():
        if len({seg for seg, _ in found}) != 1:
            raise ValueError(f"monomer {key} spans multiple explicit TER segments")
        if len({res for _, res in found}) != 1:
            raise ValueError(f"monomer {key} spans multiple source residues")
        segments[key], residues[key] = next(iter(found))
    return segments, residues


def validate_inter_residue_bonds(segments, links, explicit_segments=None,
                                 ssbonds=frozenset(), residue_keys=None):
    """Bonds across TER segments are rejected unless they are SG-SG disulfides
    with no explicit source TER between them or a matching source SSBOND."""
    for first, atom_a, second, atom_b in links:
        if segments[first] == segments[second]:
            continue
        if atom_a == "SG" and atom_b == "SG":
            if explicit_segments is not None and explicit_segments[first] == explicit_segments[second]:
                continue
            if residue_keys is not None and frozenset((residue_keys[first], residue_keys[second])) in ssbonds:
                continue
        raise ValueError(f"inter-residue bond {first}:{atom_a}-{second}:{atom_b} crosses explicit TER boundary")
    if residue_keys is not None and ssbonds:
        retained = set(residue_keys.values())
        inferred_sg = {frozenset((residue_keys[first], residue_keys[second]))
                       for first, atom_a, second, atom_b in links if atom_a == "SG" and atom_b == "SG"}
        for pair in ssbonds:
            if pair <= retained and pair not in inferred_sg:
                raise ValueError(f"declared SSBOND {sorted(pair)} missing from prepared receptor graph")


def prepare_receptor(pdb_lines, explicit_entries=None, ssbonds=frozenset()):
    templates = ResidueChemTemplates.create_from_defaults()
    polymer = Polymer.from_pdb_string("\n".join(pdb_lines) + "\n", templates, MoleculePreparation())
    monomers = polymer.get_valid_monomers()
    if len(monomers) != len(polymer.monomers):
        raise ValueError("meeko rejected receptor residues")
    text, flexible = PDBQTWriterLegacy.write_from_polymer(polymer)
    if flexible:
        raise ValueError("unexpected flexible residues")

    # Stitch every residue's template molecule with the inter-residue bonds.
    offsets, mol = {}, Chem.Mol()
    for key, monomer in monomers.items():
        offsets[key] = mol.GetNumAtoms()
        mol = Chem.CombineMols(mol, monomer.rdkit_mol)
    editable = Chem.RWMol(mol)
    links = []
    for (first, second), pairs in polymer.bonds.items():
        for raw_a, raw_b in pairs:
            a = monomers[first].mapidx_from_raw[raw_a]
            b = monomers[second].mapidx_from_raw[raw_b]
            editable.AddBond(offsets[first] + a, offsets[second] + b, Chem.BondType.SINGLE)
            links.append((first, monomers[first].atom_names[a], second, monomers[second].atom_names[b]))

    if explicit_entries is None:
        validate_inter_residue_bonds(monomer_segments(pdb_lines, monomers), links)
    else:
        explicit, residues = monomer_explicit(explicit_entries, monomers)
        validate_inter_residue_bonds(monomer_segments(pdb_lines, monomers), links,
                                     explicit, ssbonds, residues)

    # Same iteration order as write_from_polymer, verified atom by atom.
    written = pdbqt_atoms(text)
    serial_of, count = {}, 0
    for key, monomer in monomers.items():
        for index, atom in enumerate(monomer.molsetup.atoms):
            if atom.is_ignore:
                continue
            local = monomer.molsetup_mapidx[index]
            line = written[count]
            count += 1
            position = monomer.rdkit_mol.GetConformer().GetAtomPosition(local)
            symbol = monomer.rdkit_mol.GetAtomWithIdx(local).GetAtomicNum()
            if int(line[6:11]) != count or symbol != atom.atomic_num or math.dist(xyz(line), tuple(position)) > 2e-3:
                raise ValueError(f"receptor atom mapping failed at {key} serial {count}")
            serial_of[offsets[key] + local] = count
    if count != len(written):
        raise ValueError("receptor atom count mismatch")
    bonds, parents = graph_from(editable, serial_of)
    charge = sum(a.GetFormalCharge() for a in editable.GetAtoms())
    chosen = {k: m.residue_template_key for k, m in monomers.items() if m.residue_template_key != m.input_resname}
    disulfides = sorted(f"{a}-{c}" for a, b, c, d in links if b == "SG" and d == "SG")
    metadata = {serial: (editable.GetAtomWithIdx(i).GetFormalCharge(), editable.GetAtomWithIdx(i).GetIsotope()) for i, serial in serial_of.items()}
    return text, bonds, parents, metadata, dict(
        residues=len(monomers),
        formal_charge=charge,
        non_default_residue_templates=chosen,
        disulfide_bonds=disulfides,
        inter_residue_bonds=len(links),
    )

def prepare_ligand(mol):
    setups = MoleculePreparation().prepare(mol)
    if len(setups) != 1:
        raise ValueError("expected one ligand setup")
    setup = setups[0]
    text, ok, error = PDBQTWriterLegacy.write_string(setup)
    if not ok:
        raise ValueError(error)
    written = pdbqt_atoms(text)
    positions = [tuple(mol.GetConformer().GetAtomPosition(i)) for i in range(mol.GetNumAtoms())]
    kept = [a.index for a in setup.atoms if not a.is_ignore]
    serial_of = {}
    for line in written:
        matches = [i for i in kept if math.dist(xyz(line), positions[i]) < 2e-3]
        if len(matches) != 1:
            raise ValueError(f"ambiguous ligand coordinate mapping: {line}")
        serial_of[matches[0]] = int(line[6:11])
    if len(serial_of) != len(kept) or len(written) != len(kept):
        raise ValueError("ligand mapping is not one-to-one")
    rotatable = frozenset(
        frozenset(map(int, l.split()[1:3])) for l in text.splitlines() if l.startswith("BRANCH")
    )
    bonds, parents = graph_from(mol, serial_of, rotatable)
    if sum(r for _, r in bonds.values()) != len(rotatable):
        raise ValueError("BRANCH edge without covalent bond")
    return text, bonds, parents, serial_of, len(rotatable)


def publish_directory(stage, out):
    """Atomically rename `stage` to a non-existent `out` (Linux renameat2)."""
    libc = ctypes.CDLL(None, use_errno=True)
    if not sys.platform.startswith("linux") or not hasattr(libc, "renameat2"):
        raise RuntimeError("atomic no-clobber directory publication requires Linux renameat2")
    AT_FDCWD, RENAME_NOREPLACE = -100, 1
    libc.renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    libc.renameat2.restype = ctypes.c_int
    rc = libc.renameat2(AT_FDCWD, os.fsencode(stage), AT_FDCWD, os.fsencode(out), RENAME_NOREPLACE)
    if rc != 0:
        err = ctypes.get_errno()
        if err == errno.EEXIST:
            raise ValueError(f"output already exists: {out}")
        raise OSError(err, os.strerror(err), str(stage), None, str(out))


def resolve_output_path(raw):
    text = str(raw)
    stripped = text.rstrip(os.sep)
    text = stripped if stripped else text[:1]
    raw_path = Path(text)
    if not text or raw_path.name in ("", ".", ".."):
        raise ValueError(f"invalid output path: {raw!r}")
    if os.path.lexists(raw_path):
        raise ValueError(f"output already exists: {raw_path}")
    parent = raw_path.parent.resolve()
    out = parent / raw_path.name
    if os.path.lexists(out):
        raise ValueError(f"output already exists: {out}")
    return out


def run(args):
    data = read_bounded(args.input)
    load_backend()
    role = args.role
    source = {"format": args.format, "sha256": sha256(data), "source_name": Path(args.input).name}
    if role == "ligand":
        if args.format not in ("sdf", "smiles"):
            raise ValueError("ligand adapter supports SDF or one SMILES")
        if args.chains or args.drop_hetero:
            raise ValueError("receptor selection flags do not apply to ligands")
        mol, record, source_atoms, canonical, charge = ligand_from_input(
            data, args.format, args.record, args.embed, args.seed
        )
        text, bonds, parents, serial_of, torsions = prepare_ligand(mol)
        metadata = {serial: (mol.GetAtomWithIdx(i).GetFormalCharge(), mol.GetAtomWithIdx(i).GetIsotope())
                    for i, serial in serial_of.items()}
        transformations = []
        for a in mol.GetAtoms():
            i = a.GetIdx()
            neighbors = [n.GetIdx() for n in a.GetNeighbors()]
            transformations.append({
                "backend_atom_index": i, "source_atom_index": i if i < source_atoms else None,
                "prepared_serial": serial_of.get(i), "element": a.GetSymbol(),
                "generated_hydrogen": i >= source_atoms,
                "merged_into_serial": serial_of.get(neighbors[0]) if i not in serial_of and len(neighbors) == 1 else None,
            })
        details = {"record_index_zero_based": record, "canonical_isomeric_smiles": canonical,
                   "formal_charge": charge, "active_torsions": torsions, "atom_map": transformations,
                   "geometry": "ETKDGv3" if args.embed else "preserved_3d",
                   "seed": args.seed if args.embed else None}
        options = "ligand-preserve-v1; RDKit AddHs; Meeko defaults; " + details["geometry"]
    else:
        if args.format != "pdb" or args.record is not None or args.embed:
            raise ValueError("receptor supports only selected PDB; ligand options are invalid")
        source_lines = data.decode("ascii").splitlines()
        selected, original, dropped, explicit_entries = select_receptor_with_segments(
            data, args.chains, args.drop_hetero)
        text, bonds, parents, metadata, details = prepare_receptor(
            selected, explicit_entries, parse_ssbonds(source_lines))
        details["prepared_to_source_heavy_serial"] = validate_heavy_receptor(original, text)
        details["discarded_source_atoms"] = dropped
        details["chains"] = args.chains
        options = "protein-standard-v1; selected standard ATOM residues; Meeko rigid templates"
    out = resolve_output_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pdbqt = text.encode("ascii")
    manifest = manifest_text(role, role, pdbqt, options, parents, bonds, metadata)
    with tempfile.TemporaryDirectory(prefix=".fd-prepare-", dir=out.parent) as tmp:
        stage = Path(tmp) / "publish"
        stage.mkdir()
        (stage / f"{role}.pdbqt").write_bytes(pdbqt)
        fdmol = stage / f"{role}.fdmol"
        fdmol.write_text(manifest, encoding="ascii")
        # The Rust strict importer is the acceptance gate, not the adapter.
        check = subprocess.run(
            [str(Path(args.ferrumdock).resolve()), "inspect-prepared", str(fdmol)],
            timeout=120, check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        if check.returncode != 0:
            raise ValueError("strict prepared validation failed: " + check.stderr.decode("utf-8", "replace")[-4000:])
        provenance = {"schema": "fd-raw-preparation-v1", "role": role, "source": source,
                      "versions": PINNED, "policy": options, "details": details,
                      "pdbqt_sha256": sha256(pdbqt), "fdmol_sha256": sha256(manifest.encode("ascii")),
                      "strict_validator": "inspect-prepared",
                      "validator_binary_sha256": sha256(Path(args.ferrumdock).read_bytes())}
        (stage / "preparation.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        publish_directory(stage, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("receptor", "ligand"))
    parser.add_argument("--input", required=True)
    parser.add_argument("--format", choices=("pdb", "sdf", "smiles"), required=True)
    parser.add_argument("--out", required=True, help="new output directory")
    parser.add_argument("--ferrumdock", required=True, help="built strict-validator executable path")
    parser.add_argument("--record", type=int)
    parser.add_argument("--embed", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chains", help="explicit selected one-character chain IDs, e.g. AB")
    parser.add_argument("--drop-hetero", action="store_true", help="explicitly discard all selected HETATM records")
    args = parser.parse_args()
    if args.record is not None and args.record < 0:
        parser.error("--record must be nonnegative")
    if not 0 <= args.seed <= 2147483647:
        parser.error("--seed must be a nonnegative signed 32-bit integer")
    try:
        run(args)
    except (OSError, ValueError, RuntimeError, KeyError, IndexError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"preparation failed: {exc}\n")


if __name__ == "__main__":
    main()
