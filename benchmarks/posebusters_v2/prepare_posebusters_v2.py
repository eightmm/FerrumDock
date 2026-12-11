#!/usr/bin/env python3
"""Prepare the frozen PoseBusters v2 (308-target) docking benchmark locally.

Reuses FerrumDock's pinned preparation helpers (tools/prepare_input.py) for the
canonical Meeko+RDKit arm, using _protein.pdb cleanly as supplied (preserving
cofactors/ions and rejecting unsupported/incomplete structures explicitly) and
_ligand_start_conf.sdf as the independent starting conformer. Reference geometry
and fixed 5 A face-padded boxes (>= 20 A per axis) come strictly from
_ligand.sdf. Supports a separate --native-prep mode for pure-Rust WS29
qualification without mixing arms.
"""
from __future__ import annotations

import argparse
from collections import Counter
import contextlib
import datetime
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
import prepare_input as pi  # noqa: E402

SCHEMA = "fd-posebusters-v2-prepared-v1"
FACE_PADDING_ANGSTROM = 5.0
MIN_BOX_SIZE_ANGSTROM = 20.0
ALLOWED_ROLES = ("receptor", "reference", "references", "start")
REQUIRED_PREP_ROLES = ("receptor", "reference", "start")
NATIVE_TERMINI = "neutral-n"

STAGE_MISSING_SOURCE = "missing_source"
STAGE_SOURCE_EXTRACTION = "source_extraction"
STAGE_LIGAND_PARSING = "ligand_parsing"
STAGE_REFERENCE_IDENTITY = "reference_identity"
STAGE_MEEKO_LIGAND_PREP = "meeko_ligand_prep"
STAGE_MEEKO_RECEPTOR_PREP = "meeko_receptor_prep"
STAGE_NATIVE_COMPLEX_PREP = "native_complex_prep"
STAGE_OUTPUT_VERIFICATION = "output_verification"
STAGE_UNKNOWN = "unknown"
FAILURE_STAGES = (
    STAGE_MISSING_SOURCE,
    STAGE_SOURCE_EXTRACTION,
    STAGE_LIGAND_PARSING,
    STAGE_REFERENCE_IDENTITY,
    STAGE_MEEKO_LIGAND_PREP,
    STAGE_MEEKO_RECEPTOR_PREP,
    STAGE_NATIVE_COMPLEX_PREP,
    STAGE_OUTPUT_VERIFICATION,
    STAGE_UNKNOWN,
)


@contextlib.contextmanager
def _failure_stage(stage: str):
    """Attach a machine-readable failure stage at the failing operation without altering the reason."""
    try:
        yield
    except Exception as exc:
        if getattr(exc, "failure_stage", None) is None:
            exc.failure_stage = stage
        raise


def summarize_failure_stages(targets: list[dict]) -> dict[str, int]:
    """Partition unsuccessful cohort rows (prep_failed + missing_source) by failure_stage."""
    counts: Counter[str] = Counter()
    for row in targets:
        status = row["prep_status"]
        if status == "prepared":
            continue
        stage = row.get("failure_stage")
        if not isinstance(stage, str) or stage not in FAILURE_STAGES:
            stage = STAGE_MISSING_SOURCE if status == "missing_source" else STAGE_UNKNOWN
        counts[stage] += 1
    return dict(sorted(counts.items()))


def resolve_native_policy(
    native_prep: bool,
    infer_disulfides: bool = False,
    omit_incomplete_outside_box: bool = False,
    allow_fixed_zinc: bool = False,
    allow_fixed_divalent_ions: bool = False,
    observed_v2000_carbon_stereo: bool = False,
    retain_edo_gol: bool = False,
) -> dict:
    """Resolve the named native receptor policy; unsupported HETATM always fails closed.

    allow_fixed_zinc admits only the CLI's strictly validated PDB Zn(II) sites (Vina scoring);
    every other HETATM is still rejected, and Zn-free structures prepare as before.
    allow_fixed_divalent_ions is the separate Zn/Mg/Ca/Mn policy (CLI #227, Vina/Vinardo
    only; the builder always scores with vina). It is mutually exclusive with
    allow_fixed_zinc and recorded under its own hetero value, so results prepared under
    the Zn-only or default policy are never mixed with it.

    observed_v2000_carbon_stereo (ligand) and retain_edo_gol (receptor) are independent
    opt-ins that never alias omission; each adds a name segment only when requested, so
    the default policy name and bytes are unchanged.

    Incomplete residues are rejected unless outside-box omission is requested; even
    then the CLI keeps rejecting incomplete residues within its interaction shell.
    """
    if allow_fixed_zinc and allow_fixed_divalent_ions:
        raise ValueError(
            "--allow-fixed-zinc and --allow-fixed-divalent-ions are mutually exclusive"
        )
    if (
        infer_disulfides or omit_incomplete_outside_box or allow_fixed_zinc
        or allow_fixed_divalent_ions or observed_v2000_carbon_stereo or retain_edo_gol
    ) and not native_prep:
        raise ValueError(
            "--infer-disulfides/--omit-incomplete-outside-box/--allow-fixed-zinc/"
            "--allow-fixed-divalent-ions/--observed-v2000-carbon-stereo/--retain-edo-gol "
            "require --native-prep"
        )
    hetero = (
        "fixed-divalent-pdb" if allow_fixed_divalent_ions
        else "fixed-zinc-pdb" if allow_fixed_zinc else "reject"
    )
    policy = {
        "hetero": hetero,
        "termini": NATIVE_TERMINI,
        "disulfides": "infer" if infer_disulfides else "declared",
        "omit_incomplete_outside_box": bool(omit_incomplete_outside_box),
        "incomplete_residues": (
            "omit-outside-box-reject-in-pocket" if omit_incomplete_outside_box else "reject"
        ),
    }
    keys = ["hetero", "termini", "disulfides", "incomplete_residues"]
    if observed_v2000_carbon_stereo:
        policy["ligand_stereo"] = "observed-v2000-carbon-parity-3d"
        keys.append("ligand_stereo")
    if retain_edo_gol:
        policy["solvent"] = "retain-edo-gol-ccd"
        keys.append("solvent")
    policy["name"] = "native-receptor-v1/" + "/".join(f"{k}={policy[k]}" for k in keys)
    return policy


DEFAULT_NATIVE_POLICY = resolve_native_policy(True)


def _native_policy_switches(policy: dict) -> list[str]:
    needed = []
    if policy["disulfides"] != "declared":
        needed.append("--disulfides")
    if policy["omit_incomplete_outside_box"]:
        needed.append("--omit-incomplete-outside-box")
    if policy["hetero"] == "fixed-zinc-pdb":
        needed.append("--allow-fixed-zinc")
    if policy["hetero"] == "fixed-divalent-pdb":
        needed.append("--allow-fixed-divalent-ions")
    if policy.get("ligand_stereo"):
        needed.append("--observed-v2000-carbon-stereo")
    if policy.get("solvent"):
        needed.append("--retain-edo-gol")
    return needed


OMISSION_SOURCE = "complex-preparation.json:receptor.omitted_incomplete_residues"
OMISSION_LISTED_MAX = 64
_OMISSION_STR_MAX = 16


def _omission_receipt(report: dict) -> dict:
    """Derived audit observation of the CLI's incomplete-residue omission; never a gate.

    "none" = key present and empty (exact zero); "omitted" = nonzero; "unknown" = key
    absent (older CLI; callers pass {} for an absent report), never reported as zero.
    Malformed data, including a present JSON null report, raises.
    """
    base = {"source": OMISSION_SOURCE}
    unknown = {**base, "status": "unknown", "count": None, "residues": [], "residues_truncated": False}
    if not isinstance(report, dict):
        raise ValueError("preparation report omitted_incomplete_residues parent is not an object")
    if "receptor" not in report:
        return unknown
    rec = report["receptor"]
    if not isinstance(rec, dict):
        raise ValueError("receptor report for omitted_incomplete_residues is not an object")
    if "omitted_incomplete_residues" not in rec:
        return unknown
    items = rec["omitted_incomplete_residues"]
    if not isinstance(items, list):
        raise ValueError("receptor report omitted_incomplete_residues is not a list")
    residues = []
    # Every entry is validated because each is counted; only the first bound entries are kept.
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError("receptor report omitted_incomplete_residues entry is not an object")
        chain, resname, icode, resseq = (
            item.get("chain"), item.get("resname"), item.get("insertion_code"), item.get("resseq"),
        )
        if (
            not isinstance(chain, str) or not isinstance(resname, str)
            or not (icode is None or isinstance(icode, str))
            or isinstance(resseq, bool) or not isinstance(resseq, int)
            or any(len(v) > _OMISSION_STR_MAX for v in (chain, resname, icode or ""))
        ):
            raise ValueError("receptor report omitted_incomplete_residues entry is malformed")
        if i < OMISSION_LISTED_MAX:
            residues.append(
                {"chain": chain, "resseq": resseq, "insertion_code": icode, "resname": resname}
            )
    return {
        **base,
        "status": "omitted" if items else "none",
        "count": len(items),
        "residues": residues,
        "residues_truncated": len(items) > OMISSION_LISTED_MAX,
    }


def _native_receipt(stage_dir: Path, policy: dict) -> dict | None:
    """Per-target source identities of the opt-in decisions, from the CLI's own report."""
    strict = bool(policy.get("ligand_stereo") or policy.get("solvent"))
    omit = bool(policy["omit_incomplete_outside_box"])
    if not (strict or omit):
        return None
    report_path = stage_dir / "complex-preparation.json"
    if not strict and not report_path.exists():
        # Omission-only audit: an older CLI without the report is "unknown", not a failure.
        return {"incomplete_residue_omission": _omission_receipt({})}
    report = json.loads(report_path.read_text(encoding="utf-8"))
    receipt: dict = {}
    if strict:
        receipt = {
            "receptor_options": report["receptor"]["options"],
            "ligand_options": report["ligand"]["options"],
        }
    if policy.get("ligand_stereo"):
        lig = report["ligand"]
        for key in ("stereo_policy", "stereo_coordinates", "observed_parity_source_atoms"):
            if key not in lig:
                raise ValueError(f"ligand report lacks {key}; opt-in stereo policy was not applied")
        receipt["ligand_stereo_policy"] = lig["stereo_policy"]
        receipt["ligand_observed_parity_source_atoms"] = lig["observed_parity_source_atoms"]
    if policy.get("solvent"):
        rec = report["receptor"]
        if "retained_solvent_groups" not in rec:
            raise ValueError("receptor report lacks retained_solvent_groups; retention was not applied")
        receipt["retained_solvent_policy"] = rec["retained_solvent_policy"]
        receipt["retained_solvent_groups"] = rec["retained_solvent_groups"]
    if omit:
        receipt["incomplete_residue_omission"] = _omission_receipt(report)
    return receipt


def preflight_native_cli(ferrumdock_bin: Path, policy: dict) -> str:
    """Once per run: fail closed when an opted-in switch is absent from the CLI help."""
    needed = _native_policy_switches(policy)
    if not needed:
        return "not_required"
    res = subprocess.run(
        [str(ferrumdock_bin), "prepare-complex-native", "--help"],
        capture_output=True, text=True, timeout=60,
    )
    help_text = (res.stdout or "") + (res.stderr or "")
    missing = [f for f in needed if f not in help_text]
    if res.returncode != 0 or missing:
        raise ValueError(
            f"ferrumdock binary does not support native policy switch(es): {', '.join(missing) or 'help failed'}"
        )
    return "supported"


def torsion_stratum(active_torsions: int) -> str:
    """Bucket ligand active torsions into pre-specified benchmark strata."""
    if active_torsions <= 2:
        return "0-2"
    if active_torsions <= 6:
        return "3-6"
    if active_torsions <= 12:
        return "7-12"
    return "13+"


def compute_reference_box(heavy_coords: list[tuple[float, float, float]]) -> dict:
    """Fixed receptor-frame box: reference heavy-atom bbox + 5 A per face, min 20 A."""
    if not heavy_coords:
        raise ValueError("empty reference heavy-atom coordinates")
    if any(len(c) != 3 or not all(math.isfinite(v) for v in c) for c in heavy_coords):
        raise ValueError("nonfinite reference coordinate")
    low = [min(c[k] for c in heavy_coords) for k in range(3)]
    high = [max(c[k] for c in heavy_coords) for k in range(3)]
    center = [round((l + h) / 2.0, 4) for l, h in zip(low, high)]
    size = [
        round(max((h - l) + 2.0 * FACE_PADDING_ANGSTROM, MIN_BOX_SIZE_ANGSTROM), 4)
        for l, h in zip(low, high)
    ]
    return {
        "center": center,
        "size": size,
        "face_padding_angstrom": FACE_PADDING_ANGSTROM,
        "total_padding_angstrom": 2.0 * FACE_PADDING_ANGSTROM,
        "min_size_angstrom": MIN_BOX_SIZE_ANGSTROM,
        "box_policy": "known-pocket-holo-redocking",
        "source": "reference_ligand_heavy_atoms",
    }


@_failure_stage(STAGE_SOURCE_EXTRACTION)
def _safe_extract_member(
    archive: zipfile.ZipFile, info: dict, dst_path: Path
) -> bytes:
    """Read an indexed archive member safely and verify its exact SHA-256."""
    member = info["member"]
    posix = PurePosixPath(member)
    if posix.is_absolute() or ".." in posix.parts or "\\" in member:
        raise ValueError(f"unsafe archive member path: {member!r}")
    data = archive.read(member)
    digest = hashlib.sha256(data).hexdigest()
    if digest != info["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {member}: expected {info['sha256']}, got {digest}")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_bytes(data)
    return data


@_failure_stage(STAGE_SOURCE_EXTRACTION)
def _extract_raw_target(
    archive: zipfile.ZipFile, target_row: dict, raw_dir: Path
) -> dict[str, Path]:
    tid = target_row["target_id"]
    out_paths: dict[str, Path] = {}
    t_raw = raw_dir / tid
    files = target_row.get("files") or {}
    missing_roles = [r for r in REQUIRED_PREP_ROLES if not files.get(r)]
    if missing_roles:
        raise ValueError(f"missing indexed source role(s): {', '.join(missing_roles)}")
    for role in ALLOWED_ROLES:
        info = files.get(role)
        if not info:
            continue
        filename = PurePosixPath(info["member"]).name
        out_paths[role] = t_raw / filename
        if out_paths[role].is_file():
            data = out_paths[role].read_bytes()
            if hashlib.sha256(data).hexdigest() == info["sha256"]:
                continue
        _safe_extract_member(archive, info, out_paths[role])
    return out_paths


@_failure_stage(STAGE_LIGAND_PARSING)
def _parse_single_sdf(path: Path, role: str):
    Chem = pi.Chem
    try:
        sup = Chem.SDMolSupplier(str(path), sanitize=True, removeHs=False, strictParsing=True)
    except OSError as exc:
        if not Path(path).is_file():
            exc.failure_stage = STAGE_SOURCE_EXTRACTION
        raise
    mols = [m for m in sup if m is not None]
    if len(sup) != 1 or len(mols) != 1:
        raise ValueError(f"expected single valid molecule in {role} ({path.name})")
    mol = mols[0]
    if mol.GetNumConformers() < 1:
        raise ValueError(f"missing 3D conformer in {role} ({path.name})")
    return mol


@_failure_stage(STAGE_REFERENCE_IDENTITY)
def _match_start_to_ref_heavy(mol_start, mol_ref) -> tuple[dict[int, int], list[int], list[int]]:
    """Map heavy atom indices in mol_start -> mol_ref, verifying identity and chirality."""
    Chem = pi.Chem
    ref_heavy_indices = [i for i, a in enumerate(mol_ref.GetAtoms()) if a.GetAtomicNum() > 1]
    start_heavy_indices = [i for i, a in enumerate(mol_start.GetAtoms()) if a.GetAtomicNum() > 1]
    if len(ref_heavy_indices) != len(start_heavy_indices) or not ref_heavy_indices:
        raise ValueError("heavy atom count mismatch between reference and start_conf")

    ref_h = Chem.RemoveHs(mol_ref)
    start_h = Chem.RemoveHs(mol_start)
    if Chem.GetFormalCharge(ref_h) != Chem.GetFormalCharge(start_h):
        raise ValueError("formal charge mismatch between reference and start_conf")
    smi_ref = Chem.MolToSmiles(ref_h, isomericSmiles=True)
    smi_start = Chem.MolToSmiles(start_h, isomericSmiles=True)
    if smi_ref != smi_start:
        raise ValueError(f"reference vs start_conf identity mismatch: {smi_ref} != {smi_start}")

    # Prefer identity atom order if elements, formal charges, bonds, and stereo match 1-to-1.
    identity_ok = ref_h.GetNumAtoms() == start_h.GetNumAtoms() and ref_h.GetNumBonds() == start_h.GetNumBonds()
    if identity_ok:
        for idx in range(ref_h.GetNumAtoms()):
            ra, sa = ref_h.GetAtomWithIdx(idx), start_h.GetAtomWithIdx(idx)
            if (
                ra.GetAtomicNum() != sa.GetAtomicNum()
                or ra.GetFormalCharge() != sa.GetFormalCharge()
                or ra.GetChiralTag() != sa.GetChiralTag()
            ):
                identity_ok = False
                break
        if identity_ok:
            for idx in range(ref_h.GetNumBonds()):
                rb, sb = ref_h.GetBondWithIdx(idx), start_h.GetBondWithIdx(idx)
                if (
                    rb.GetBeginAtomIdx() != sb.GetBeginAtomIdx()
                    or rb.GetEndAtomIdx() != sb.GetEndAtomIdx()
                    or rb.GetBondType() != sb.GetBondType()
                ):
                    identity_ok = False
                    break
    if identity_ok:
        return (
            {start_heavy_indices[k]: ref_heavy_indices[k] for k in range(len(ref_heavy_indices))},
            start_heavy_indices,
            ref_heavy_indices,
        )

    match = start_h.GetSubstructMatch(ref_h, useChirality=True)
    if len(match) != len(ref_heavy_indices):
        raise ValueError("unable to find chiral heavy-atom mapping between reference and start_conf")
    return (
        {start_heavy_indices[start_k]: ref_heavy_indices[ref_k] for ref_k, start_k in enumerate(match)},
        start_heavy_indices,
        ref_heavy_indices,
    )


@_failure_stage(STAGE_MEEKO_RECEPTOR_PREP)
def _prepare_meeko_receptor(pdb_bytes: bytes) -> tuple[str, dict, dict, dict, dict]:
    """Strictly convert supplied _protein.pdb via Meeko Polymer, failing closed on missing/untemplated atoms."""
    pdb_text = pdb_bytes.decode("utf-8", errors="replace")
    raw_lines = pdb_text.splitlines()
    raw_heavy = [
        l for l in raw_lines
        if l.startswith(("ATOM  ", "HETATM")) and (len(l) < 78 or l[76:78].strip() not in ("H", "D"))
    ]
    if not raw_heavy:
        raise ValueError("empty receptor heavy atoms")

    Chem = pi.Chem
    templates = pi.ResidueChemTemplates.create_from_defaults()
    try:
        polymer = pi.Polymer.from_pdb_string(pdb_text, templates, pi.MoleculePreparation())
    except Exception as exc:
        msg = " ".join(str(exc).split())
        raise ValueError(f"meeko receptor parse failed: {msg or type(exc).__name__}")
    monomers = polymer.get_valid_monomers()
    if len(monomers) != len(polymer.monomers):
        bad = [f"{k}:{m.input_resname}" for k, m in polymer.monomers.items() if k not in monomers][:5]
        raise ValueError(f"meeko rejected receptor residues: {', '.join(bad)}")
    try:
        text, flexible = pi.PDBQTWriterLegacy.write_from_polymer(polymer)
    except Exception as exc:
        raise ValueError(f"meeko write_from_polymer failed: {exc}")
    if flexible:
        raise ValueError("unexpected flexible residues in rigid receptor")

    out_heavy = [l for l in pi.pdbqt_atoms(text) if l[77:].strip() not in ("H", "HD")]
    if len(out_heavy) != len(raw_heavy):
        raise ValueError(
            f"receptor heavy-atom count changed ({len(raw_heavy)} -> {len(out_heavy)}; unsupported or omitted residue)"
        )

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

    written = pi.pdbqt_atoms(text)
    serial_of, count = {}, 0
    for key, monomer in monomers.items():
        for index, atom in enumerate(monomer.molsetup.atoms):
            if atom.is_ignore:
                continue
            local = monomer.molsetup_mapidx[index]
            line = written[count]
            count += 1
            pos = monomer.rdkit_mol.GetConformer().GetAtomPosition(local)
            sym = monomer.rdkit_mol.GetAtomWithIdx(local).GetAtomicNum()
            if int(line[6:11]) != count or sym != atom.atomic_num or math.dist(pi.xyz(line), tuple(pos)) > 2e-3:
                raise ValueError(f"receptor atom mapping failed at {key} serial {count}")
            serial_of[offsets[key] + local] = count
    if count != len(written):
        raise ValueError("receptor atom count mismatch")
    bonds, parents = pi.graph_from(editable, serial_of)
    metadata = {
        serial: (editable.GetAtomWithIdx(i).GetFormalCharge(), editable.GetAtomWithIdx(i).GetIsotope())
        for i, serial in serial_of.items()
    }
    return text, bonds, parents, metadata, {
        "residues": len(monomers),
        "heavy_atoms": len(out_heavy),
        "inter_residue_bonds": len(links),
    }


@_failure_stage(STAGE_OUTPUT_VERIFICATION)
def _run_fd_validation(ferrumdock_bin: Path, target_dir: Path) -> None:
    for role in ("receptor.fdmol", "ligand.fdmol"):
        res = subprocess.run(
            [str(ferrumdock_bin), "inspect-prepared", str(target_dir / role)],
            capture_output=True, text=True, timeout=60,
        )
        if res.returncode != 0:
            raise ValueError(f"inspect-prepared {role} failed: {(res.stderr or res.stdout).strip()[:240]}")
    res = subprocess.run(
        [
            str(ferrumdock_bin), "score-complex",
            "--receptor", str(target_dir / "receptor.fdmol"),
            "--ligand", str(target_dir / "ligand.fdmol"),
            "--scoring", "vina",
        ],
        capture_output=True, text=True, timeout=60,
    )
    if res.returncode != 0:
        raise ValueError(f"score-complex vina failed: {(res.stderr or res.stdout).strip()[:240]}")


@_failure_stage(STAGE_OUTPUT_VERIFICATION)
def _write_reference_and_box(
    target_dir: Path,
    tid: str,
    mol_ref,
    serial_to_ref_idx: dict[int, int],
    ref_sdf_path: Path,
    rec_pdb_path: Path,
    shared_box: dict | None = None,
) -> dict:
    ref_conf = mol_ref.GetConformer()
    heavy_rows = []
    heavy_coords = []
    for serial, ref_idx in sorted(serial_to_ref_idx.items()):
        pt = ref_conf.GetAtomPosition(ref_idx)
        coord = [round(float(pt.x), 6), round(float(pt.y), 6), round(float(pt.z), 6)]
        elem = mol_ref.GetAtomWithIdx(ref_idx).GetSymbol()
        heavy_coords.append(tuple(coord))
        heavy_rows.append({
            "serial": serial,
            "atom_name": f"{elem}{serial}",
            "element": elem,
            "coords": coord,
            "ref_atom_idx": ref_idx,
        })
    (target_dir / "crystal_ligand_heavy.json").write_text(
        json.dumps(heavy_rows, indent=2) + "\n", encoding="utf-8"
    )
    graph_map = {
        "target_id": tid,
        "heavy_serial_to_ref_atom_idx": {str(s): idx for s, idx in sorted(serial_to_ref_idx.items())},
        "ref_heavy_count": len(heavy_rows),
        "ref_sdf": str(ref_sdf_path.resolve()),
        "rec_pdb": str(rec_pdb_path.resolve()),
    }
    (target_dir / "ligand_graph_map.json").write_text(
        json.dumps(graph_map, indent=2) + "\n", encoding="utf-8"
    )
    box = compute_reference_box(heavy_coords)
    if shared_box is not None and box != shared_box:
        raise ValueError("final box differs from the shared pre-preparation reference box")
    box["target_id"] = tid
    (target_dir / "box.json").write_text(json.dumps(box, indent=2) + "\n", encoding="utf-8")
    return box


def _prepare_one_meeko(
    row: dict,
    raw_paths: dict[str, Path],
    targets_dir: Path,
    ferrumdock_bin: Path,
) -> dict:
    tid = row["target_id"]
    with _failure_stage(STAGE_SOURCE_EXTRACTION):
        ref_path = raw_paths["reference"]
        start_path = raw_paths["start"]
        rec_path = raw_paths["receptor"]
    with _failure_stage(STAGE_LIGAND_PARSING):
        mol_ref = _parse_single_sdf(ref_path, "reference")
        mol_start = _parse_single_sdf(start_path, "start")
    with _failure_stage(STAGE_REFERENCE_IDENTITY):
        start_to_ref, _, _ = _match_start_to_ref_heavy(mol_start, mol_ref)

    with _failure_stage(STAGE_MEEKO_LIGAND_PREP):
        Chem = pi.Chem
        mol_start_h = Chem.AddHs(mol_start, addCoords=True)
        # AddHs preserves existing indices 0..mol_start.GetNumAtoms()-1.
        lig_text, lig_bonds, lig_parents, lig_serial_of, active_torsions = pi.prepare_ligand(mol_start_h)
        lig_meta = {
            serial: (mol_start_h.GetAtomWithIdx(i).GetFormalCharge(), mol_start_h.GetAtomWithIdx(i).GetIsotope())
            for i, serial in lig_serial_of.items()
        }
        serial_to_ref = {
            lig_serial_of[start_idx]: ref_idx
            for start_idx, ref_idx in start_to_ref.items()
        }
        if len(serial_to_ref) != len(start_to_ref):
            raise ValueError("ligand heavy serial bijection incomplete")

    with _failure_stage(STAGE_SOURCE_EXTRACTION):
        rec_bytes = rec_path.read_bytes()
    with _failure_stage(STAGE_MEEKO_RECEPTOR_PREP):
        rec_text, rec_bonds, rec_parents, rec_meta, rec_info = _prepare_meeko_receptor(rec_bytes)

    with _failure_stage(STAGE_OUTPUT_VERIFICATION):
        stage_dir = targets_dir / tid
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True)
        try:
            rec_bytes_out = rec_text.encode("ascii")
            lig_bytes_out = lig_text.encode("ascii")
            (stage_dir / "receptor.pdbqt").write_bytes(rec_bytes_out)
            (stage_dir / "ligand.pdbqt").write_bytes(lig_bytes_out)
            (stage_dir / "receptor.fdmol").write_text(
                pi.manifest_text(
                    f"{tid}-receptor", "receptor", rec_bytes_out,
                    "posebusters-v2 protein PDB as supplied; Meeko rigid templates",
                    rec_parents, rec_bonds, rec_meta,
                ),
                encoding="ascii",
            )
            (stage_dir / "ligand.fdmol").write_text(
                pi.manifest_text(
                    f"{tid}-ligand", "ligand", lig_bytes_out,
                    "posebusters-v2 ligand_start_conf.sdf; RDKit AddHs; Meeko defaults",
                    lig_parents, lig_bonds, lig_meta,
                ),
                encoding="ascii",
            )
            box = _write_reference_and_box(
                stage_dir, tid, mol_ref, serial_to_ref,
                ref_path, rec_path,
            )
            _run_fd_validation(ferrumdock_bin, stage_dir)
            prepared_sha256 = {
                fn: pi.sha256((stage_dir / fn).read_bytes())
                for fn in ("receptor.pdbqt", "receptor.fdmol", "ligand.pdbqt", "ligand.fdmol", "box.json")
            }
        except Exception:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise

    return {
        "prep_status": "prepared",
        "prep_arm": "meeko_canonical",
        "active_torsions": active_torsions,
        "torsion_stratum": torsion_stratum(active_torsions),
        "box": box,
        "receptor_info": rec_info,
        "target_dir": str(stage_dir),
        "prepared_sha256": prepared_sha256,
    }


@_failure_stage(STAGE_OUTPUT_VERIFICATION)
def _map_pdbqt_heavy_to_start(lig_pdbqt: str, mol_start) -> dict[int, int]:
    """Match prepared heavy PDBQT serials to start_conf atom indices by exact coordinates."""
    conf = mol_start.GetConformer()
    start_heavy = [
        (i, (float(conf.GetAtomPosition(i).x), float(conf.GetAtomPosition(i).y), float(conf.GetAtomPosition(i).z)))
        for i, a in enumerate(mol_start.GetAtoms()) if a.GetAtomicNum() > 1
    ]
    serial_to_start: dict[int, int] = {}
    for line in pi.pdbqt_atoms(lig_pdbqt):
        if line[77:].strip() in ("H", "HD"):
            continue
        pos = pi.xyz(line)
        hits = [i for i, xyz_i in start_heavy if math.dist(pos, xyz_i) < 5e-3]
        if len(hits) != 1:
            raise ValueError(f"ambiguous native ligand heavy coordinate match at serial {line[6:11].strip()}")
        serial_to_start[int(line[6:11])] = hits[0]
    if len(serial_to_start) != len(start_heavy) or len(set(serial_to_start.values())) != len(start_heavy):
        raise ValueError("native ligand heavy-atom bijection failed")
    return serial_to_start


def _prepare_one_native(
    row: dict,
    raw_paths: dict[str, Path],
    targets_dir: Path,
    ferrumdock_bin: Path,
    cache_dir: Path | None,
    policy: dict | None = None,
) -> dict:
    """Prepare a target using pure-Rust ferrumdock prepare-complex-native (separate WS29 arm)."""
    tid = row["target_id"]
    with _failure_stage(STAGE_SOURCE_EXTRACTION):
        ref_path = raw_paths["reference"]
        start_path = raw_paths["start"]
        rec_path = raw_paths["receptor"]
    with _failure_stage(STAGE_LIGAND_PARSING):
        mol_ref = _parse_single_sdf(ref_path, "reference")
        mol_start = _parse_single_sdf(start_path, "start")
    with _failure_stage(STAGE_REFERENCE_IDENTITY):
        start_to_ref, _, _ = _match_start_to_ref_heavy(mol_start, mol_ref)
        # One box, fixed by the reference ligand before preparation, feeds both the
        # omission switch and box.json; _write_reference_and_box rejects any drift.
        ref_conf = mol_ref.GetConformer()
        shared_box = compute_reference_box([
            tuple(round(float(v), 6) for v in (pt.x, pt.y, pt.z))
            for pt in (
                ref_conf.GetAtomPosition(a.GetIdx())
                for a in mol_ref.GetAtoms() if a.GetAtomicNum() > 1
            )
        ])

    policy = policy or DEFAULT_NATIVE_POLICY
    with _failure_stage(STAGE_NATIVE_COMPLEX_PREP):
        stage_dir = targets_dir / tid
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        # No --drop-hetero: the CLI rejects any receptor HETATM instead of stripping it;
        # --allow-fixed-zinc / --allow-fixed-divalent-ions (opt-in, mutually exclusive)
        # admit only their validated fixed-ion sites.
        cmd = [
            str(ferrumdock_bin), "prepare-complex-native",
            "--pdb", str(rec_path),
            "--termini", policy["termini"],
            "--sdf", str(start_path),
            "--hydrogens", "keep",
            "--scoring", "vina",
            "--out-dir", str(stage_dir),
        ]
        if policy["disulfides"] != "declared":
            cmd.extend(["--disulfides", policy["disulfides"]])
        if policy["hetero"] == "fixed-zinc-pdb":
            cmd.append("--allow-fixed-zinc")
        elif policy["hetero"] == "fixed-divalent-pdb":
            cmd.append("--allow-fixed-divalent-ions")
        if policy.get("ligand_stereo"):
            cmd.append("--observed-v2000-carbon-stereo")
        if policy.get("solvent"):
            cmd.append("--retain-edo-gol")
        if cache_dir is not None:
            cmd.extend(["--cache-dir", str(cache_dir)])
        # The box lives in private temp storage, never in the stage directory, so the
        # omission box is the exact final box without leaking an extra published file.
        with tempfile.TemporaryDirectory(prefix="fd-pb2-box-") as box_tmp:
            if policy["omit_incomplete_outside_box"]:
                box_path = Path(box_tmp) / "omit_box.json"
                box_path.write_text(
                    json.dumps({"center": shared_box["center"], "size": shared_box["size"]}) + "\n",
                    encoding="utf-8",
                )
                cmd.extend(["--omit-incomplete-outside-box", str(box_path)])
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if res.returncode != 0:
            shutil.rmtree(stage_dir, ignore_errors=True)
            msg = " ".join((res.stderr or res.stdout).strip().splitlines()[:3])
            raise ValueError(msg[:240] or "prepare-complex-native failed")

    with _failure_stage(STAGE_OUTPUT_VERIFICATION):
        try:
            lig_pdbqt = (stage_dir / "ligand.pdbqt").read_text(encoding="ascii")
            serial_to_start = _map_pdbqt_heavy_to_start(lig_pdbqt, mol_start)
            serial_to_ref = {s: start_to_ref[si] for s, si in serial_to_start.items()}
            if len(serial_to_ref) != len(start_to_ref):
                raise ValueError("native ligand heavy-atom bijection failed")
            active_torsions = sum(1 for l in lig_pdbqt.splitlines() if l.startswith("BRANCH"))
            box = _write_reference_and_box(
                stage_dir, tid, mol_ref, serial_to_ref,
                ref_path, rec_path, shared_box,
            )
            _run_fd_validation(ferrumdock_bin, stage_dir)
            receipt = _native_receipt(stage_dir, policy)
            prepared_sha256 = {
                fn: pi.sha256((stage_dir / fn).read_bytes())
                for fn in ("receptor.pdbqt", "receptor.fdmol", "ligand.pdbqt", "ligand.fdmol", "box.json")
            }
        except Exception:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise

    meta = {
        "prep_status": "prepared",
        "prep_arm": "rust_native",
        "active_torsions": active_torsions,
        "torsion_stratum": torsion_stratum(active_torsions),
        "box": box,
        "target_dir": str(stage_dir),
        "prepared_sha256": prepared_sha256,
    }
    if receipt is not None:
        meta["native_preparation_receipt"] = receipt
    return meta


def prepare_cohort(
    source_manifest_path: Path,
    archive_path: Path,
    data_dir: Path,
    ferrumdock_bin: Path,
    out_manifest_path: Path,
    native_prep: bool = False,
    limit: int = 0,
    cache_dir: Path | None = None,
    infer_disulfides: bool = False,
    omit_incomplete_outside_box: bool = False,
    allow_fixed_zinc: bool = False,
    allow_fixed_divalent_ions: bool = False,
    observed_v2000_carbon_stereo: bool = False,
    retain_edo_gol: bool = False,
) -> dict:
    """Prepare PoseBusters v2 targets cleanly and emit a 308-row manifest retaining failures."""
    policy = resolve_native_policy(
        native_prep, infer_disulfides, omit_incomplete_outside_box, allow_fixed_zinc,
        allow_fixed_divalent_ions, observed_v2000_carbon_stereo, retain_edo_gol,
    )
    preflight = preflight_native_cli(ferrumdock_bin, policy) if native_prep else None
    pi.load_backend()
    src = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if src.get("schema") != "fd-posebusters-v2-source-v1":
        raise ValueError(f"unexpected source manifest schema: {src.get('schema')!r}")

    raw_dir = data_dir / "raw"
    targets_dir = data_dir / ("targets_native" if native_prep else "targets")
    raw_dir.mkdir(parents=True, exist_ok=True)
    targets_dir.mkdir(parents=True, exist_ok=True)

    rows = src["targets"][:limit] if limit > 0 else src["targets"]
    out_targets = []
    with zipfile.ZipFile(archive_path) as archive:
        for idx, row in enumerate(rows, 1):
            tid = row["target_id"]
            base = {
                "target_id": tid,
                "pdb_id": row["pdb_id"],
                "ccd_id": row["ccd_id"],
                "exact_pdb_overlap": bool(row["exact_pdb_overlap"]),
                "source_status": row["source_status"],
            }
            if row["source_status"] != "indexed":
                base["prep_status"] = "missing_source"
                base["failure_stage"] = STAGE_MISSING_SOURCE
                base["rejection_reason"] = f"missing roles: {row.get('missing_roles')}"
                out_targets.append(base)
                continue
            try:
                with _failure_stage(STAGE_SOURCE_EXTRACTION):
                    raw_paths = _extract_raw_target(archive, row, raw_dir)
                if native_prep:
                    prep_meta = _prepare_one_native(
                        row, raw_paths, targets_dir, ferrumdock_bin, cache_dir, policy
                    )
                else:
                    prep_meta = _prepare_one_meeko(row, raw_paths, targets_dir, ferrumdock_bin)
                base.update(prep_meta)
            except Exception as exc:
                stage = getattr(exc, "failure_stage", None)
                base["prep_status"] = "prep_failed"
                base["failure_stage"] = (
                    stage if isinstance(stage, str) and stage in FAILURE_STAGES else STAGE_UNKNOWN
                )
                base["rejection_reason"] = str(exc)
            out_targets.append(base)
            if idx % 25 == 0 or idx == len(rows):
                ok_n = sum(1 for r in out_targets if r["prep_status"] == "prepared")
                print(f"[{idx}/{len(rows)}] prepared={ok_n}/{len(out_targets)}", flush=True)

    status_counts = dict(Counter(r["prep_status"] for r in out_targets))
    strata_counts = dict(
        Counter(r["torsion_stratum"] for r in out_targets if r["prep_status"] == "prepared")
    )
    failure_stages = summarize_failure_stages(out_targets)
    manifest = {
        "schema": SCHEMA,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prep_arm": "rust_native" if native_prep else "meeko_canonical",
        "source_manifest_sha256": pi.sha256(source_manifest_path.read_bytes()),
        "ferrumdock_bin_sha256": pi.sha256(ferrumdock_bin.read_bytes()),
        "tools": {p: version(p) for p in ("rdkit", "meeko")},
        **(
            {"native_preparation_policy": {**policy, "cli_preflight": preflight}}
            if native_prep else {}
        ),
        "box_contract": {
            "policy": "known-pocket-holo-redocking",
            "face_padding_angstrom": FACE_PADDING_ANGSTROM,
            "min_size_angstrom": MIN_BOX_SIZE_ANGSTROM,
        },
        "summary": {
            "planned": len(out_targets),
            "prepared": status_counts.get("prepared", 0),
            "prep_failed": status_counts.get("prep_failed", 0),
            "missing_source": status_counts.get("missing_source", 0),
            "prepared_torsion_strata": dict(sorted(strata_counts.items())),
            "failure_stages": failure_stages,
        },
        "targets": out_targets,
    }
    out_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    out_manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=REPO_ROOT / "data/local/posebusters_v2/source_manifest.json",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=REPO_ROOT / "data/local/posebusters_v2/posebusters_paper_data.zip",
    )
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data/local/posebusters_v2")
    parser.add_argument("--ferrumdock", type=Path, required=True)
    parser.add_argument("--native-prep", action="store_true")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--infer-disulfides", action="store_true",
                        help="native-only: pass --disulfides infer")
    parser.add_argument("--omit-incomplete-outside-box", action="store_true",
                        help="native-only: omit incomplete residues far from the final reference box")
    parser.add_argument("--allow-fixed-zinc", action="store_true",
                        help="native-only: pass --allow-fixed-zinc (validated PDB Zn(II) kept as fixed ions)")
    parser.add_argument("--allow-fixed-divalent-ions", action="store_true",
                        help="native-only: pass --allow-fixed-divalent-ions (validated PDB Zn/Mg/Ca/Mn "
                             "kept as fixed ions; mutually exclusive with --allow-fixed-zinc)")
    parser.add_argument("--observed-v2000-carbon-stereo", action="store_true",
                        help="native-only: pass --observed-v2000-carbon-stereo (observed-parity neutral "
                             "carbon centers of a V2000 start SDF)")
    parser.add_argument("--retain-edo-gol", action="store_true",
                        help="native-only: pass --retain-edo-gol (complete neutral unlinked EDO/GOL "
                             "kept as fixed receptor atoms; never omitted)")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        resolve_native_policy(
            args.native_prep, args.infer_disulfides, args.omit_incomplete_outside_box,
            args.allow_fixed_zinc, args.allow_fixed_divalent_ions,
            args.observed_v2000_carbon_stereo, args.retain_edo_gol,
        )
    except ValueError as exc:
        parser.error(str(exc))

    out_path = args.out or (
        args.data_dir / ("prepared_native_manifest.json" if args.native_prep else "prepared_manifest.json")
    )
    manifest = prepare_cohort(
        source_manifest_path=args.source_manifest.resolve(),
        archive_path=args.archive.resolve(),
        data_dir=args.data_dir.resolve(),
        ferrumdock_bin=args.ferrumdock.resolve(),
        out_manifest_path=out_path.resolve(),
        native_prep=args.native_prep,
        limit=args.limit,
        cache_dir=args.cache_dir.resolve() if args.cache_dir else None,
        infer_disulfides=args.infer_disulfides,
        omit_incomplete_outside_box=args.omit_incomplete_outside_box,
        allow_fixed_zinc=args.allow_fixed_zinc,
        allow_fixed_divalent_ions=args.allow_fixed_divalent_ions,
        observed_v2000_carbon_stereo=args.observed_v2000_carbon_stereo,
        retain_edo_gol=args.retain_edo_gol,
    )
    print(json.dumps(manifest["summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
