#!/usr/bin/env python3
"""Prepare the frozen PoseBusters v2 (308-target) docking benchmark locally.

Reuses FerrumDock's pinned preparation helpers (tools/meeko_offline.py) for the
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
import re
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
import meeko_offline as pi  # noqa: E402
import meeko_receptor  # noqa: E402

SCHEMA = "fd-posebusters-v2-prepared-v1"
FACE_PADDING_ANGSTROM = 5.0
MIN_BOX_SIZE_ANGSTROM = 20.0
ALLOWED_ROLES = ("receptor", "reference", "references", "start")
REQUIRED_PREP_ROLES = ("receptor", "reference", "start")
NATIVE_TERMINI = "neutral-n"
NATIVE_REPORT_SCHEMA = "ferrumdock-native-complex-preparation-v1"
# (report block, digest field, source role or published file it must match)
NATIVE_REPORT_DIGESTS = (
    ("receptor", "source_sha256", "receptor"),
    ("ligand", "source_sha256", "start"),
    ("receptor", "receptor_pdbqt_sha256", "receptor.pdbqt"),
    ("receptor", "receptor_fdmol_sha256", "receptor.fdmol"),
    ("ligand", "ligand_pdbqt_sha256", "ligand.pdbqt"),
    ("ligand", "ligand_fdmol_sha256", "ligand.fdmol"),
)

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
    retain_sulfate: bool = False,
    retain_dms: bool = False,
    model_gol_oh: bool = False,
    retain_peg: bool = False,
    observed_v2000_phosphorus_stereo: bool = False,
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
    the default policy name and bytes are unchanged. retain_sulfate (receptor, PDB SO4 kept
    as fixed atoms) is a third independent opt-in: it does not alias or imply EDO/GOL
    retention, fixed ions or omission, and PB2 never passes --drop-hetero, so the CLI's
    mutual exclusion with it cannot trigger. retain_dms (receptor, standalone neutral PDB DMS
    kept as fixed atoms with approximate charges) is a fourth independent opt-in with the same
    properties and its own name segment.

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
        or retain_sulfate or retain_dms or model_gol_oh or retain_peg or observed_v2000_phosphorus_stereo
    ) and not native_prep:
        raise ValueError(
            "--infer-disulfides/--omit-incomplete-outside-box/--allow-fixed-zinc/"
            "--allow-fixed-divalent-ions/--observed-v2000-carbon-stereo/--retain-edo-gol/--retain-sulfate/--retain-dms "
            "--model-gol-oh/--retain-peg/--observed-v2000-phosphorus-stereo require --native-prep"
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
    if observed_v2000_phosphorus_stereo:
        policy["ligand_phosphorus_stereo"] = "observed-v2000-neutral-oxo-pv-parity-3d"
        keys.append("ligand_phosphorus_stereo")
    if retain_edo_gol:
        policy["solvent"] = "retain-edo-gol-ccd"
        keys.append("solvent")
    if retain_sulfate:
        policy["sulfate"] = "retain-so4-ccd"
        keys.append("sulfate")
    if retain_dms:
        policy["dms"] = "retain-dms-ccd"
        keys.append("dms")
    if model_gol_oh:
        policy["gol_oh"] = "model-gol-oh-v1"
        keys.append("gol_oh")
    if retain_peg:
        policy["peg"] = "retain-peg-v1"
        keys.append("peg")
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
    if policy.get("ligand_phosphorus_stereo"):
        needed.append("--observed-v2000-phosphorus-stereo")
    if policy.get("solvent"):
        needed.append("--retain-edo-gol")
    if policy.get("sulfate"):
        needed.append("--retain-sulfate")
    if policy.get("dms"):
        needed.append("--retain-dms")
    if policy.get("gol_oh"):
        needed.append("--model-gol-oh")
    if policy.get("peg"):
        needed.append("--retain-peg")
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


SULFATE_POLICY = "so4-ccd-v1"
SULFATE_CHARGE_DOMAIN = "native-gasteiger12-sulfate-approx-v1"
SULFATE_ATOM_NAMES = ["S", "O1", "O2", "O3", "O4"]
SULFATE_FORMAL_CHARGES = [0, 0, 0, -1, -1]
SULFATE_FORMAL_TOTAL = -2
# Partial charges are printed with 6 decimals: the sum of five rounded values may differ from
# the printed total by <= 3e-6, and the unrounded total is -2 to < 1e-8 (Rust test).
SULFATE_CHARGE_TOLERANCE = 1e-5
SOLVENT_POLICY = "edo-gol-ccd-v1"
GOL_OH_POLICY = "gol-missing-oh-modeled-v1"
PEG_POLICY = "peg-ccd-v1"
PEG_CCD = (["O1", "C1", "C2", "O2", "C3", "C4", "O4"],
           [("HO1", "O1"), ("H11", "C1"), ("H12", "C1"), ("H21", "C2"),
            ("H22", "C2"), ("H31", "C3"), ("H32", "C3"), ("H41", "C4"),
            ("H42", "C4"), ("HO4", "O4")])
DMS_POLICY = "dms-ccd-v1"
DMS_CHARGE_DOMAIN = "native-gasteiger12-dms-approx-v1"
DMS_OPTION_TOKEN = "retain-dms=" + DMS_POLICY
DMS_OBSERVED_OPTION_TOKEN = "dms-hydrogens=observed-complete-v1"
LIGAND_STEREO_POLICY = "native-stereo-v2000-observed-carbon-parity-3d-v1"
LIGAND_STEREO_COORDINATES = "source-atom-block-3d-angstrom-v1"
# CCD heavy atoms and (hydrogen, parent) pairs, from fd-chem native_receptor/source.rs EDO_SPEC/GOL_SPEC.
SOLVENT_CCD = {
    "EDO": (
        ["C1", "O1", "C2", "O2"],
        [("H11", "C1"), ("H12", "C1"), ("HO1", "O1"), ("H21", "C2"), ("H22", "C2"), ("HO2", "O2")],
    ),
    "GOL": (
        ["C1", "O1", "C2", "O2", "C3", "O3"],
        [("H11", "C1"), ("H12", "C1"), ("HO1", "O1"), ("H2", "C2"), ("HO2", "O2"),
         ("H31", "C3"), ("H32", "C3"), ("HO3", "O3")],
    ),
}
# fd-chem native_receptor/source.rs DMS_SPEC: CCD order, parents are the two methyl carbons.
DMS_CCD = (
    ["S", "O", "C1", "C2"],
    [("H11", "C1"), ("H12", "C1"), ("H13", "C1"), ("H21", "C2"), ("H22", "C2"), ("H23", "C2")],
)
SOURCE_HYDROGEN_FIELDS = (
    "atom_name", "parent_atom_name", "source_serial", "source_line", "source_ordinal",
    "source_formal_charge", "output_identity", "output_serial", "merged_parent_output_serial",
    "transferred_charge_e",
)
RESIDUE_IDENTITY_FIELDS = ("model", "chain", "residue_seq", "insertion_code")
FIXED_ION_CHARGE_DOMAIN = "native-gasteiger12-fixed-formal-ion-v1"
FIXED_ZINC_POLICY = "zn-pdb-hetatm-v1"
FIXED_DIVALENT_POLICY = "divalent-pdb-hetatm-v1"
FIXED_ION_SPECS = {
    "fixed-zinc-pdb": (FIXED_ZINC_POLICY, {("ZN", "ZN", "Zn")}),
    "fixed-divalent-pdb": (
        FIXED_DIVALENT_POLICY,
        {("ZN", "ZN", "Zn"), ("MG", "MG", "Mg"), ("CA", "CA", "Ca"), ("MN", "MN", "Mn")},
    ),
}
FIXED_ION_RECEIPT_KEYS = (
    "fixed_ion_policy", "charge_domain", "ad4_compatible", "fixed_ion_count", "fixed_ions",
)
FIXED_ION_ENTRY_KEYS = (
    "source_serial", "source_line", "model", "chain", "residue_name", "residue_seq",
    "insertion_code", "atom_name", "element", "formal_charge", "position_angstrom",
    "output_serial",
)
SELECTION_IDENTITY_NAMES = (
    "residue", "source_serial", "source_line", "source_ordinal", "output_serial",
)
SOLVENT_RECEIPT_KEYS = (
    "retained_solvent_policy", "retained_solvent_group_count", "retained_solvent_groups",
)
GOL_OH_RECEIPT_KEYS = (
    "modeled_gol_oh_policy", "modeled_gol_oh_count", "modeled_gol_oh_hydrogens",
)
PEG_RECEIPT_KEYS = (
    "retained_peg_policy", "retained_peg_group_count", "retained_peg_groups",
)
SULFATE_RECEIPT_KEYS = (
    "retained_sulfate_policy", "retained_sulfate_charge_domain",
    "retained_sulfate_group_count", "retained_sulfate_groups",
)
DMS_RECEIPT_KEYS = (
    "retained_dms_policy", "retained_dms_charge_domain",
    "retained_dms_group_count", "retained_dms_groups",
)


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_pos_int(v) -> bool:
    return _is_int(v) and v >= 1


def _is_num(v) -> bool:
    """Finite real number (never bool); an int too large for a float is not finite-representable."""
    if isinstance(v, bool):
        return False
    if isinstance(v, float):
        return math.isfinite(v)
    if isinstance(v, int):
        try:
            return math.isfinite(float(v))
        except OverflowError:
            return False
    return False


def _is_char(v) -> bool:
    return isinstance(v, str) and len(v) == 1


def _int_list(v, n: int | None, positive: bool = False, distinct: bool = False) -> bool:
    check = _is_pos_int if positive else _is_int
    return (
        isinstance(v, list) and (n is None or len(v) == n) and all(check(x) for x in v)
        and (not distinct or len(set(v)) == len(v))
    )


def _residue_key(g: dict, what: str) -> tuple:
    """Typed residue identity exactly as the CLI emits it (model/insertion code may be null)."""
    model, chain, seq, icode = g.get("model"), g.get("chain"), g.get("residue_seq"), g.get("insertion_code")
    if (
        not (model is None or _is_int(model)) or not _is_char(chain) or not _is_int(seq)
        or not (icode is None or _is_char(icode))
    ):
        raise ValueError(f"receptor report {what} residue identity is malformed")
    return (model, chain, seq, icode)


def _sulfate_group(g, what: str) -> tuple:
    if not isinstance(g, dict):
        raise ValueError(f"receptor report {what} is not an object")
    key = _residue_key(g, what)
    if g.get("residue_name") != "SO4":
        raise ValueError(f"receptor report {what} residue_name is not SO4")
    if g.get("policy") != SULFATE_POLICY or g.get("charge_domain") != SULFATE_CHARGE_DOMAIN:
        raise ValueError(f"receptor report {what} policy/domain is unexpected")
    if g.get("atom_names") != SULFATE_ATOM_NAMES:
        raise ValueError(f"receptor report {what} atom_names are not S,O1-O4")
    if not _int_list(g.get("source_serials"), 5, distinct=True):
        raise ValueError(f"receptor report {what} source_serials is malformed")
    for name in ("source_lines", "source_ordinals", "output_serials"):
        if not _int_list(g.get(name), 5, positive=True, distinct=True):
            raise ValueError(f"receptor report {what} {name} is malformed")
    formal = g.get("formal_charges")
    if not _int_list(formal, 5) or formal != SULFATE_FORMAL_CHARGES:
        raise ValueError(f"receptor report {what} formal_charges are not the CCD SO4 charges")
    declared = g.get("source_formal_charges")
    if (
        not isinstance(declared, list) or len(declared) != 5
        or not all(d is None or (_is_int(d) and d == f) for d, f in zip(declared, formal))
    ):
        raise ValueError(f"receptor report {what} source_formal_charges conflict with CCD SO4")
    if not _is_int(g.get("formal_total_e")) or g["formal_total_e"] != SULFATE_FORMAL_TOTAL:
        raise ValueError(f"receptor report {what} formal_total_e is not -2")
    pc, total = g.get("partial_charges_e"), g.get("partial_total_e")
    if not isinstance(pc, list) or len(pc) != 5 or not all(_is_num(v) for v in pc) or not _is_num(total):
        raise ValueError(f"receptor report {what} partial charges are malformed")
    if abs(sum(pc) - total) > SULFATE_CHARGE_TOLERANCE:
        raise ValueError(f"receptor report {what} partial_total_e is not the sum of partial_charges_e")
    if abs(total - SULFATE_FORMAL_TOTAL) > SULFATE_CHARGE_TOLERANCE:
        raise ValueError(f"receptor report {what} partial charge is not conserved at -2")
    return key


def _sulfate_receipt(rec: dict) -> dict:
    """Strictly typed copy of the CLI's retained-sulfate receipt; any gap raises.

    Called only when --retain-sulfate was requested, so a report from an older CLI that
    lacks the keys fails the row instead of being read as "zero sulfate groups".
    """
    for key in ("retained_sulfate_policy", "retained_sulfate_charge_domain",
                "retained_sulfate_group_count", "retained_sulfate_groups"):
        if key not in rec:
            raise ValueError(f"receptor report lacks {key}; sulfate retention was not applied")
    if rec["retained_sulfate_policy"] != SULFATE_POLICY:
        raise ValueError("receptor report retained_sulfate_policy is not " + SULFATE_POLICY)
    if rec["retained_sulfate_charge_domain"] != SULFATE_CHARGE_DOMAIN:
        raise ValueError("receptor report retained_sulfate_charge_domain is unexpected")
    count, groups = rec["retained_sulfate_group_count"], rec["retained_sulfate_groups"]
    if not _is_int(count) or count < 0 or not isinstance(groups, list) or len(groups) != count:
        raise ValueError("receptor report retained_sulfate group count does not match its groups")
    keys, seen = set(), {"source_lines": set(), "source_ordinals": set(), "output_serials": set()}
    for i, g in enumerate(groups):
        keys.add(_sulfate_group(g, f"retained_sulfate group {i}"))
        for name, used in seen.items():
            if used & set(g[name]):
                raise ValueError(f"receptor report retained_sulfate groups share {name}")
            used.update(g[name])
    if len(keys) != len(groups):
        raise ValueError("receptor report retained_sulfate groups repeat a residue identity")
    return {
        "retained_sulfate_policy": rec["retained_sulfate_policy"],
        "retained_sulfate_charge_domain": rec["retained_sulfate_charge_domain"],
        "retained_sulfate_group_count": count,
        "retained_sulfate_groups": groups,
    }


def _source_hydrogens(
    g: dict, what: str, heavy_serials: list, heavy_lines: list, ccd=None, ordered: bool = False,
    modeled=None,
) -> None:
    """Complete CCD observed-H identity with the CLI's fixed united-atom disposition.

    The CLI always prepares with UnitedNonpolarPolarRetained: a hydrogen on a carbon is
    merged into that carbon (no output atom, charge transferred); one on an oxygen stays an
    explicit output atom at its source coordinates. The CLI emits output_serials as the
    heavy atoms in CCD order, then the retained hydrogens in CCD order, so each merged
    hydrogen must name its parent's heavy position and each retained one its own position.
    A modeled retained hydrogen (`modeled`, by CCD name) keeps its slot in that full layout
    but has no source record.
    """
    heavy, layout = ccd or SOLVENT_CCD[g["residue_name"]]
    retained_names = [name for name, parent in layout if not parent.startswith("C")]
    if modeled is not None and modeled not in retained_names:
        raise ValueError(f"receptor report {what} modeled hydrogen is not a retained CCD hydrogen")
    pairs = [p for p in layout if p[0] != modeled]
    hs = g["source_hydrogens"]
    if not isinstance(hs, list):
        raise ValueError(f"receptor report {what} source_hydrogens is not a list")
    for h in hs:
        if not isinstance(h, dict) or any(k not in h for k in SOURCE_HYDROGEN_FIELDS):
            raise ValueError(f"receptor report {what} source hydrogen is malformed")
    if sorted((h["atom_name"], h["parent_atom_name"]) for h in hs if isinstance(h["atom_name"], str)
              and isinstance(h["parent_atom_name"], str)) != sorted(pairs) or len(hs) != len(pairs):
        raise ValueError(f"receptor report {what} observed hydrogens are not the complete CCD set")
    if ordered and [(h["atom_name"], h["parent_atom_name"]) for h in hs] != pairs:
        raise ValueError(f"receptor report {what} observed hydrogens are not in CCD order")
    out = g["output_serials"]
    if len(out) != len(heavy) + len(retained_names):
        raise ValueError(f"receptor report {what} output_serials do not match its heavy and retained hydrogen atoms")
    heavy_pos = dict(zip(heavy, out))
    retained_pos = dict(zip(retained_names, out[len(heavy):]))
    serials, lines, ordinals = [], [], []
    retained_out, merged_parent = [], {}
    for h in hs:
        if (
            not _is_int(h["source_serial"]) or not _is_pos_int(h["source_line"])
            or not _is_pos_int(h["source_ordinal"])
            or not (h["source_formal_charge"] is None or (_is_int(h["source_formal_charge"]) and h["source_formal_charge"] == 0))
        ):
            raise ValueError(f"receptor report {what} source hydrogen identity is malformed")
        serials.append(h["source_serial"]); lines.append(h["source_line"]); ordinals.append(h["source_ordinal"])
        parent_is_carbon = h["parent_atom_name"].startswith("C")
        want = "merged-into-parent" if parent_is_carbon else "retained"
        if h["output_identity"] != want:
            raise ValueError(f"receptor report {what} source hydrogen output identity contradicts its parent")
        if want == "retained":
            if (
                not _is_pos_int(h["output_serial"]) or h["output_serial"] != retained_pos[h["atom_name"]]
                or h["merged_parent_output_serial"] is not None or h["transferred_charge_e"] is not None
            ):
                raise ValueError(f"receptor report {what} retained source hydrogen is malformed")
            retained_out.append(h["output_serial"])
        else:
            parent_serial = h["merged_parent_output_serial"]
            if (
                h["output_serial"] is not None or not _is_pos_int(parent_serial)
                or parent_serial != heavy_pos[h["parent_atom_name"]] or not _is_num(h["transferred_charge_e"])
                or merged_parent.setdefault(h["parent_atom_name"], parent_serial) != parent_serial
            ):
                raise ValueError(f"receptor report {what} merged source hydrogen is malformed")
    if (
        len(set(serials + heavy_serials)) != len(serials) + len(heavy_serials)
        or len(set(lines + heavy_lines)) != len(lines) + len(heavy_lines)
        or len(set(ordinals)) != len(ordinals)
        or len(set(retained_out)) != len(retained_out)
        or len(set(merged_parent.values())) != len(merged_parent)
        or set(retained_out) & set(merged_parent.values())
    ):
        raise ValueError(f"receptor report {what} source hydrogen identities are not distinct")


def _solvent_group(g, what: str, modeled=None) -> tuple:
    """Validate one retained EDO/GOL group; returns (residue key, provenance class or None)."""
    if not isinstance(g, dict):
        raise ValueError(f"receptor report {what} is not an object")
    key = _residue_key(g, what)
    if g.get("residue_name") not in SOLVENT_CCD:
        raise ValueError(f"receptor report {what} residue_name is not EDO/GOL")
    heavy = SOLVENT_CCD[g["residue_name"]][0]
    if g.get("atom_names") != heavy:
        raise ValueError(f"receptor report {what} atom_names are not the CCD heavy atoms")
    if not _int_list(g.get("source_serials"), len(heavy), distinct=True):
        raise ValueError(f"receptor report {what} source_serials is malformed")
    if not _int_list(g.get("source_lines"), len(heavy), positive=True, distinct=True):
        raise ValueError(f"receptor report {what} source_lines is malformed")
    out = g.get("output_serials")
    if not _int_list(out, None, positive=True, distinct=True) or len(out) < len(heavy):
        raise ValueError(f"receptor report {what} output_serials is malformed")
    has_src, has_hs = "hydrogen_source" in g, "source_hydrogens" in g
    if has_src != has_hs:
        raise ValueError(f"receptor report {what} hydrogen provenance is half-present")
    if not has_src:
        return key, None
    src, hs = g["hydrogen_source"], g["source_hydrogens"]
    if src not in ("observed-source", "modeled-heavy-only") or not isinstance(hs, list):
        raise ValueError(f"receptor report {what} hydrogen provenance is malformed")
    if (src != "modeled-heavy-only") != bool(hs):
        raise ValueError(f"receptor report {what} hydrogen_source contradicts source_hydrogens")
    if hs:
        _source_hydrogens(g, what, g["source_serials"], g["source_lines"], modeled=modeled)
    return key, src


def _solvent_hydrogen_receipt(groups: list, modeled=None) -> str:
    """Validate every retained group; return the source-hydrogen provenance class.

    "none" = no retained groups (a true zero); "unknown" = groups from an older CLI that
    emitted no hydrogen provenance on any group; "observed-source", "modeled-heavy-only" or
    "mixed" otherwise. Any malformed group, half-present provenance, or a mix of legacy and
    current groups raises (the CLI never emits it), regardless of group order.
    """
    if not isinstance(groups, list):
        raise ValueError("receptor report retained_solvent_groups is not a list")
    keys, classes, used = set(), [], set()
    for i, g in enumerate(groups):
        key, cls = _solvent_group(g, f"retained_solvent group {i}",
                                  None if modeled is None or not isinstance(g, dict)
                                  else modeled.get(_residue_key(g, "solvent")))
        keys.add(key)
        classes.append(cls)
        if used & set(g["output_serials"]):
            raise ValueError("receptor report retained_solvent groups share output_serials")
        used.update(g["output_serials"])
    if len(keys) != len(groups):
        raise ValueError("receptor report retained_solvent groups repeat a residue identity")
    if not groups:
        return "none"
    if all(c is None for c in classes):
        return "unknown"
    if any(c is None for c in classes):
        raise ValueError("receptor report retained_solvent groups mix legacy and current provenance")
    return classes[0] if len(set(classes)) == 1 and not modeled else "mixed"


def _dms_group(g, what: str) -> tuple:
    """Validate one retained DMS group; returns (residue key, hydrogen provenance class).

    Unlike EDO/GOL, the hydrogen provenance keys are mandatory (a DMS group only exists in
    a CLI that emits them) and the united-atom output is exactly the four heavy atoms.
    """
    if not isinstance(g, dict):
        raise ValueError(f"receptor report {what} is not an object")
    key = _residue_key(g, what)
    if g.get("residue_name") != "DMS":
        raise ValueError(f"receptor report {what} residue_name is not DMS")
    heavy = DMS_CCD[0]
    if g.get("atom_names") != heavy:
        raise ValueError(f"receptor report {what} atom_names are not S,O,C1,C2")
    if not _int_list(g.get("source_serials"), len(heavy), distinct=True):
        raise ValueError(f"receptor report {what} source_serials is malformed")
    if not _int_list(g.get("source_lines"), len(heavy), positive=True, distinct=True):
        raise ValueError(f"receptor report {what} source_lines is malformed")
    if not _int_list(g.get("output_serials"), len(heavy), positive=True, distinct=True):
        raise ValueError(f"receptor report {what} output_serials are not the four united-atom heavy atoms")
    if "hydrogen_source" not in g or "source_hydrogens" not in g:
        raise ValueError(f"receptor report {what} lacks hydrogen provenance")
    src, hs = g["hydrogen_source"], g["source_hydrogens"]
    if src not in ("observed-source", "modeled-heavy-only") or not isinstance(hs, list):
        raise ValueError(f"receptor report {what} hydrogen provenance is malformed")
    if (src == "observed-source") != bool(hs):
        raise ValueError(f"receptor report {what} hydrogen_source contradicts source_hydrogens")
    if hs:
        _source_hydrogens(g, what, g["source_serials"], g["source_lines"], DMS_CCD, ordered=True)
        for h in hs:
            if h["output_identity"] != "merged-into-parent" or h["merged_parent_output_serial"] != (
                g["output_serials"][heavy.index(h["parent_atom_name"])]
            ):
                raise ValueError(f"receptor report {what} methyl hydrogen is not merged into its parent carbon")
    return key, src


def _dms_receipt(rec: dict, options: str) -> dict:
    """Strictly typed copy of the CLI's retained-DMS receipt; any gap or contradiction raises.

    Called only when --retain-dms was requested, so a report without the keys fails the row
    instead of being read as "zero DMS groups"; an opted-in true zero (count 0, empty list,
    no option token) is distinct from a missing or malformed receipt.
    """
    for key in ("retained_dms_policy", "retained_dms_charge_domain",
                "retained_dms_group_count", "retained_dms_groups"):
        if key not in rec:
            raise ValueError(f"receptor report lacks {key}; DMS retention was not applied")
    if rec["retained_dms_policy"] != DMS_POLICY:
        raise ValueError("receptor report retained_dms_policy is not " + DMS_POLICY)
    if rec["retained_dms_charge_domain"] != DMS_CHARGE_DOMAIN:
        raise ValueError("receptor report retained_dms_charge_domain is unexpected")
    count, groups = rec["retained_dms_group_count"], rec["retained_dms_groups"]
    if not _is_int(count) or count < 0 or not isinstance(groups, list) or len(groups) != count:
        raise ValueError("receptor report retained_dms group count does not match its groups")
    keys, classes = set(), []
    seen = {"source_serials": set(), "source_lines": set(), "output_serials": set()}
    for i, g in enumerate(groups):
        key, cls = _dms_group(g, f"retained_dms group {i}")
        keys.add(key)
        classes.append(cls)
        for name, used in seen.items():
            if used & set(g[name]):
                raise ValueError(f"receptor report retained_dms groups share {name}")
            used.update(g[name])
        for h in g["source_hydrogens"]:
            for name, field in (("source_serials", "source_serial"), ("source_lines", "source_line")):
                if h[field] in seen[name]:
                    raise ValueError(f"receptor report retained_dms groups share {name}")
                seen[name].add(h[field])
    if len(keys) != len(groups):
        raise ValueError("receptor report retained_dms groups repeat a residue identity")
    if (DMS_OPTION_TOKEN in options.split()) != bool(groups):
        raise ValueError("receptor report options contradict the retained DMS groups")
    if (DMS_OBSERVED_OPTION_TOKEN in options.split()) != ("observed-source" in classes):
        raise ValueError("receptor report options contradict the DMS hydrogen provenance")
    provenance = (
        "none" if not groups
        else classes[0] if len(set(classes)) == 1 else "mixed"
    )
    return {
        "retained_dms_policy": rec["retained_dms_policy"],
        "retained_dms_charge_domain": rec["retained_dms_charge_domain"],
        "retained_dms_group_count": count,
        "retained_dms_groups": groups,
        "retained_dms_hydrogen_provenance": provenance,
    }


def _group_values(g: dict, name: str) -> list:
    """Validated heavy-atom values plus, for source_lines, every observed source-H line."""
    values = list(g[name])
    if name == "source_lines":
        values += [h["source_line"] for h in g.get("source_hydrogens", [])]
    return values


def _versioned_list(rec, prefix, policy, count_suffix, list_suffix):
    keys = (prefix + "_policy", prefix + count_suffix, prefix + list_suffix)
    if any(k not in rec for k in keys):
        raise ValueError(f"receptor report lacks requested {prefix} receipt")
    version, count, rows = (rec[k] for k in keys)
    if version != policy or not _is_int(count) or count < 0 or not isinstance(rows, list) or len(rows) != count:
        raise ValueError(f"receptor report {prefix} receipt is malformed")
    return {k: rec[k] for k in keys}


def _gol_receipt(rec):
    receipt = _versioned_list(rec, "modeled_gol_oh", GOL_OH_POLICY, "_count", "_hydrogens")
    groups = rec.get("retained_solvent_groups")
    if not isinstance(groups, list):
        raise ValueError("receptor report lacks retained solvent groups")
    if any(not isinstance(g, dict) or any(k not in g for k in RESIDUE_IDENTITY_FIELDS) for g in groups):
        raise ValueError("receptor report selection identity is incomplete")
    modeled = {}
    for h in receipt["modeled_gol_oh_hydrogens"]:
        if not isinstance(h, dict):
            raise ValueError("receptor report modeled GOL hydrogen is malformed")
        if any(k not in h for k in RESIDUE_IDENTITY_FIELDS):
            raise ValueError("receptor report modeled GOL hydrogen identity is incomplete")
        key = _residue_key(h, "modeled GOL hydrogen")
        matches = [g for g in groups if _residue_key(g, "solvent") == key]
        name = h.get("atom_name")
        if len(matches) != 1 or key in modeled or name not in ("HO1", "HO2", "HO3"):
            raise ValueError("receptor report modeled GOL hydrogen has no unique group")
        g = matches[0]
        parent = name[1:]
        if g.get("residue_name") != "GOL" or h.get("residue_name") != "GOL" or h.get("parent_atom_name") != parent:
            raise ValueError("receptor report modeled GOL hydrogen parent is invalid")
        # Validate group first before indexing its arrays or hydrogen rows.
        _solvent_group(g, "modeled GOL group", name)
        if "source_hydrogens" not in g:
            raise ValueError("receptor report modeled GOL group lacks hydrogen provenance")
        idx = g["atom_names"].index(parent)
        observed = g["source_hydrogens"]
        retained = [x["output_serial"] for x in observed if x["output_identity"] == "retained"]
        out = h.get("output_serial")
        heavy_out = g["output_serials"][:6]
        pos = h.get("position_angstrom")
        if (len(observed) != 7 or len(g["output_serials"]) != 9 or len(heavy_out) != 6
                or h.get("source_serial", 1) is not None or h.get("hydrogen_source") != "modeled"
                or h.get("policy") != GOL_OH_POLICY or not _is_pos_int(out)
                or out not in g["output_serials"] or out in retained
                or not _is_int(h.get("parent_source_serial"))
                or not _is_pos_int(h.get("parent_source_line"))
                or not _is_pos_int(h.get("parent_output_serial"))
                or h.get("parent_source_serial") != g["source_serials"][idx]
                or h.get("parent_source_line") != g["source_lines"][idx]
                or h.get("parent_output_serial") != heavy_out[idx]
                or out != g["output_serials"][6 + (int(name[-1]) - 1)]
                or not isinstance(pos, list) or len(pos) != 3 or not all(_is_num(x) for x in pos)):
            raise ValueError("receptor report modeled GOL hydrogen mapping is malformed")
        for source_h in observed:
            if (source_h["output_identity"] == "retained" and source_h["output_serial"] !=
                    g["output_serials"][6 + int(source_h["atom_name"][-1]) - 1]):
                raise ValueError("receptor report modeled GOL source hydrogen output is malformed")
            if (source_h["output_identity"] == "merged-into-parent"
                    and source_h["merged_parent_output_serial"] != heavy_out[g["atom_names"].index(source_h["parent_atom_name"])]):
                raise ValueError("receptor report modeled GOL source hydrogen parent is malformed")
        modeled[key] = name
    return receipt, modeled


def _peg_receipt(rec):
    receipt = _versioned_list(rec, "retained_peg", PEG_POLICY, "_group_count", "_groups")
    keys, seen = set(), {name: set() for name in ("source_serials", "source_lines", "output_serials")}
    for g in receipt["retained_peg_groups"]:
        if not isinstance(g, dict):
            raise ValueError("receptor report PEG group is malformed")
        key = _residue_key(g, "PEG group")
        if key in keys or g.get("residue_name") != "PEG" or g.get("atom_names") != PEG_CCD[0]:
            raise ValueError("receptor report PEG group identity is malformed")
        keys.add(key)
        if (not _int_list(g.get("source_serials"), 7, distinct=True)
                or not _int_list(g.get("source_lines"), 7, positive=True, distinct=True)
                or not _int_list(g.get("output_serials"), 9, positive=True, distinct=True)):
            raise ValueError("receptor report PEG group atoms are malformed")
        hs, src = g.get("source_hydrogens"), g.get("hydrogen_source")
        if not isinstance(hs, list) or src not in ("observed-source", "modeled-heavy-only") or (src == "observed-source") != bool(hs):
            raise ValueError("receptor report PEG hydrogen provenance is malformed")
        if hs:
            _source_hydrogens(g, "PEG group", g["source_serials"], g["source_lines"], PEG_CCD, ordered=True)
            heavy_out = g["output_serials"][:7]
            for h in hs:
                if h["output_identity"] == "merged-into-parent" and h["merged_parent_output_serial"] != heavy_out[PEG_CCD[0].index(h["parent_atom_name"])]:
                    raise ValueError("receptor report PEG hydrogen parent is malformed")
                if h["output_identity"] == "retained" and h["output_serial"] != g["output_serials"][7 + (h["atom_name"] == "HO4")]:
                    raise ValueError("receptor report PEG hydrogen output is malformed")
        for field, used in seen.items():
            vals = list(g[field])
            if field in ("source_serials", "source_lines"):
                vals += [h[field[:-1]] for h in hs]
            if len(set(vals)) != len(vals) or used.intersection(vals):
                raise ValueError(f"receptor report PEG groups share {field}")
            used.update(vals)
    return receipt


def _fixed_ion_selection(rec, policy) -> list:
    """Validate the fixed ion block of a receptor report and return its records."""
    ion_spec = FIXED_ION_SPECS.get(policy["hetero"])
    present_ion_keys = [k for k in FIXED_ION_RECEIPT_KEYS if k in rec]
    if ion_spec is None:
        if present_ion_keys:
            raise ValueError("receptor report contains unrequested fixed_ion receipt")
        ions = []
    elif not present_ion_keys:
        ions = []
    else:
        want_ion_policy, allowed_ion_kinds = ion_spec
        if len(present_ion_keys) != len(FIXED_ION_RECEIPT_KEYS):
            raise ValueError("receptor report fixed ion selection is incomplete")
        if rec["fixed_ion_policy"] != want_ion_policy:
            raise ValueError("receptor report fixed_ion_policy contradicts requested hetero policy")
        if rec["charge_domain"] != FIXED_ION_CHARGE_DOMAIN or rec["ad4_compatible"] is not False:
            raise ValueError("receptor report fixed ion metadata is malformed")
        ions = rec["fixed_ions"]
        if (
            not isinstance(ions, list) or not ions
            or not _is_int(rec["fixed_ion_count"]) or rec["fixed_ion_count"] != len(ions)
        ):
            raise ValueError("receptor report fixed ion selection is malformed")
        for ion in ions:
            if not isinstance(ion, dict) or any(k not in ion for k in FIXED_ION_ENTRY_KEYS):
                raise ValueError("receptor report fixed ion identity is incomplete")
            pos = ion["position_angstrom"]
            kind = (ion["residue_name"], ion["atom_name"], ion["element"])
            if (
                not all(isinstance(v, str) for v in kind) or kind not in allowed_ion_kinds
                or not _is_int(ion["formal_charge"]) or ion["formal_charge"] != 2
                or not isinstance(pos, list) or len(pos) != 3 or not all(_is_num(x) for x in pos)
            ):
                raise ValueError("receptor report fixed ion entry is malformed")
    return ions


def _selection_values(g: dict, name: str) -> list:
    plural, hydrogens = g.get(name + "s", []), g.get("source_hydrogens", [])
    if not isinstance(plural, list) or not (
        isinstance(hydrogens, list) and all(isinstance(h, dict) for h in hydrogens)
    ):
        raise ValueError(f"receptor report selection {name} is malformed")
    values = list(plural)
    if name in g:
        values.append(g[name])
    if name != "output_serial":
        values.extend(h[name] for h in hydrogens if name in h and h[name] is not None)
    return values


def _claim_selection_identities(groups: list, seen: dict) -> None:
    """Require each group to own residue and record identities absent from seen."""
    for g in groups:
        if not isinstance(g, dict) or any(k not in g for k in RESIDUE_IDENTITY_FIELDS):
            raise ValueError("receptor report selection identity is incomplete")
        key = _residue_key(g, "selection")
        if key in seen["residue"]:
            raise ValueError("receptor report groups share residue identity")
        seen["residue"].add(key)
        for name in SELECTION_IDENTITY_NAMES[1:]:
            values = _selection_values(g, name)
            if any(not _is_int(v) or (name != "source_serial" and v < 1) for v in values):
                raise ValueError(f"receptor report selection {name} is malformed")
            if len(values) != len(set(values)) or seen[name].intersection(values):
                raise ValueError(f"receptor report groups share {name}")
            seen[name].update(values)


def _fixed_ion_tokens(policy, ions) -> dict:
    return {
        "fixed-ions=" + FIXED_ZINC_POLICY: policy["hetero"] == "fixed-zinc-pdb" and bool(ions),
        "fixed-ions=" + FIXED_DIVALENT_POLICY: policy["hetero"] == "fixed-divalent-pdb" and bool(ions),
    }


def _claims_fixed_ions(rec) -> bool:
    if not isinstance(rec, dict):
        return False
    options = rec.get("options")
    return any(k in rec for k in FIXED_ION_RECEIPT_KEYS) or (
        isinstance(options, str) and any(t.startswith("fixed-ion") for t in options.split())
    )


def _fixed_ion_fields(rec, ions: list) -> dict:
    """Forward only attested ion data, limited to the validated per-ion fields."""
    if not ions:
        return {}
    fields = {k: rec[k] for k in FIXED_ION_RECEIPT_KEYS}
    fields["fixed_ions"] = [{k: ion[k] for k in FIXED_ION_ENTRY_KEYS} for ion in ions]
    return fields


def _fixed_ion_receipt(rec: dict, policy: dict, families: list) -> dict:
    """Ion checks for reports outside the GOL/PEG gate.

    families holds retained groups that their own receipt functions already validated.
    Option provenance was already checked by _check_report_provenance.
    """
    ions = _fixed_ion_selection(rec, policy)
    seen = {k: set() for k in SELECTION_IDENTITY_NAMES}
    for g in families:
        seen["residue"].add(_residue_key(g, "selection"))
        for name in SELECTION_IDENTITY_NAMES[1:]:
            seen[name].update(v for v in _selection_values(g, name) if _is_int(v))
    _claim_selection_identities(ions, seen)
    return _fixed_ion_fields(rec, ions)


def _check_dropped_hetero(rec: dict) -> None:
    if "dropped_hetero_count" in rec and (
        not _is_int(rec["dropped_hetero_count"]) or rec["dropped_hetero_count"] != 0
    ):
        raise ValueError("receptor report dropped_hetero_count contradicts strict hetero policy")


def _check_hetero_provenance(rec: dict, policy: dict) -> None:
    """Fixed-ion claims and hetero option tokens must match the requested hetero policy.

    PB2 never passes --drop-hetero, so any drop or hetero= token contradicts it. Options
    absent from a legacy report are not required; then no ion claim can be attested.
    """
    for k in rec:
        if k.startswith("fixed_ion") and k not in FIXED_ION_RECEIPT_KEYS:
            raise ValueError(f"receptor report contains unrequested selection field {k}")
    ions = _fixed_ion_selection(rec, policy)
    if "options" in rec and not isinstance(rec["options"], str):
        raise ValueError("receptor report options are not a string")
    tokens = rec.get("options", "").split()
    expected = _fixed_ion_tokens(policy, ions)
    if any(t.startswith(("drop-hetero", "--drop-hetero", "hetero=")) for t in tokens):
        raise ValueError("receptor report options contain conflicting selection provenance")
    if any(t.startswith("fixed-ion") and t not in expected for t in tokens):
        raise ValueError("receptor report options contain conflicting selection provenance")
    if any(tokens.count(t) != int(required) for t, required in expected.items()):
        raise ValueError("receptor report options contradict selection provenance")


def _unique_keys(pairs: list) -> dict:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("preparation report repeats a key")
    return out


def _load_native_report(report_path: Path, policy: dict, digests: dict | None,
                        required: bool) -> dict | None:
    """The checked report, or None only when an optional report is absent.

    A present report that cannot be read, parsed or checked fails the row in every mode.
    """
    try:
        text = report_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        if required or report_path.is_symlink():
            raise
        return None
    report = json.loads(text, object_pairs_hook=_unique_keys)
    _check_report_provenance(report, digests, policy)
    return report


def _check_report_provenance(report, digests: dict | None, policy: dict) -> None:
    """Check a present report before anything in it is forwarded or ignored.

    A report with neither a schema nor a digest field predates the binding and stays usable.
    digests maps source roles and file names to verified hashes. Without it only the form
    of each claim is checked. Fields a legacy report never recorded are not required.
    """
    if not isinstance(report, dict):
        raise ValueError("preparation report parent is not an object")
    for name in ("receptor", "ligand"):
        if name in report and not isinstance(report[name], dict):
            raise ValueError(f"preparation report {name} is not an object")
    blocks = {name: report.get(name, {}) for name in ("receptor", "ligand")}
    _check_dropped_hetero(blocks["receptor"])
    _check_hetero_provenance(blocks["receptor"], policy)
    claimed = any(field in blocks[name] for name, field, _ in NATIVE_REPORT_DIGESTS)
    if "schema" not in report and not claimed:
        return
    if report.get("schema") != NATIVE_REPORT_SCHEMA:
        raise ValueError("preparation report schema is not " + NATIVE_REPORT_SCHEMA)
    for name, field, source in NATIVE_REPORT_DIGESTS:
        value = blocks[name].get(field)
        if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
            raise ValueError(f"preparation report digest {name}.{field} is missing or malformed")
        if digests is not None and value != digests.get(source):
            raise ValueError(f"preparation report digest {name}.{field} does not match {source}")
    if "dropped_hetero_count" not in blocks["receptor"]:
        raise ValueError("receptor report lacks dropped_hetero_count")


def _new_receptor_receipt_checks(rec, policy):
    """Cross-check identities and provenance emitted by the GOL/PEG-capable CLI."""
    solvent_on = bool(policy.get("solvent") or policy.get("gol_oh"))
    gol_on = bool(policy.get("gol_oh"))
    peg_on = bool(policy.get("peg"))
    sulfate_on = bool(policy.get("sulfate"))
    dms_on = bool(policy.get("dms"))
    allowed_selection_keys: set[str] = set()
    for enabled, label, keys in (
        (solvent_on, "retained_solvent", SOLVENT_RECEIPT_KEYS),
        (gol_on, "modeled_gol_oh", GOL_OH_RECEIPT_KEYS),
        (peg_on, "retained_peg", PEG_RECEIPT_KEYS),
        (sulfate_on, "retained_sulfate", SULFATE_RECEIPT_KEYS),
        (dms_on, "retained_dms", DMS_RECEIPT_KEYS),
    ):
        if enabled:
            allowed_selection_keys.update(keys)
        elif any(k in rec for k in keys):
            raise ValueError(f"receptor report contains unrequested {label} receipt")
    ions = _fixed_ion_selection(rec, policy)
    if ions:
        allowed_selection_keys.update(FIXED_ION_RECEIPT_KEYS)
    for k in rec:
        if k not in allowed_selection_keys and k.startswith((
            "retained_", "modeled_", "fixed_ion", "omitted_solvent", "solvent_omission",
        )):
            raise ValueError(f"receptor report contains unrequested selection field {k}")
    _check_dropped_hetero(rec)
    families = []
    for enabled, key in (
        (solvent_on, "retained_solvent_groups"),
        (sulfate_on, "retained_sulfate_groups"),
        (dms_on, "retained_dms_groups"),
        (peg_on, "retained_peg_groups"),
    ):
        if enabled:
            families.extend(rec[key])
    _claim_selection_identities(families + ions, {k: set() for k in SELECTION_IDENTITY_NAMES})
    tokens = rec["options"].split()
    solvent = rec["retained_solvent_groups"] if solvent_on else []
    modeled = rec["modeled_gol_oh_hydrogens"] if gol_on else []
    peg = rec["retained_peg_groups"] if peg_on else []
    sulfate = rec["retained_sulfate_groups"] if sulfate_on else []
    dms = rec["retained_dms_groups"] if dms_on else []
    expected = {
        "retain-solvent=edo-gol-ccd-v1": solvent_on and bool(solvent),
        "solvent-hydrogens=observed-with-modeled-gol-oh-v1": gol_on and bool(modeled),
        "solvent-hydrogens=observed-complete-v1": (
            solvent_on and not modeled and any(g.get("source_hydrogens") for g in solvent)
        ),
        "retain-peg=peg-ccd-v1": peg_on and bool(peg),
        "peg-hydrogens=observed-complete-v1": peg_on and any(g.get("source_hydrogens") for g in peg),
        "retain-sulfate=so4-ccd-v1": sulfate_on and bool(sulfate),
        DMS_OPTION_TOKEN: dms_on and bool(dms),
        DMS_OBSERVED_OPTION_TOKEN: dms_on and any(g["source_hydrogens"] for g in dms),
        **_fixed_ion_tokens(policy, ions),
    }
    known_prefixes = tuple({token.split("=", 1)[0] + "=" for token in expected})
    for t in tokens:
        if t in expected:
            continue
        if (
            t.startswith(known_prefixes)
            or t.startswith((
                "retain-", "fixed-ion", "model-gol-oh", "gol-oh", "omit-solvent",
                "drop-hetero", "hetero=", "solvent=", "peg=", "sulfate=", "dms=",
                "report=", "--",
            ))
            or "-hydrogens=" in t or t.endswith("-hydrogens")
        ):
            raise ValueError("receptor report options contain conflicting selection provenance")
    for token, required in expected.items():
        if tokens.count(token) != int(required):
            raise ValueError("receptor report options contradict selection provenance")
    disulfide_tokens = [t for t in tokens if t == "disulfides" or t.startswith("disulfides=")]
    if policy["disulfides"] == "declared":
        if disulfide_tokens:
            raise ValueError("receptor report options contain unrequested disulfide provenance")
    elif any(t != "disulfides=infer" for t in disulfide_tokens) or len(disulfide_tokens) > 1:
        raise ValueError("receptor report options contain conflicting disulfide provenance")
    omit_tokens = [
        t for t in tokens
        if t == "omit-incomplete-outside-box" or t.startswith("omit-incomplete-outside-box=")
    ]
    if not policy["omit_incomplete_outside_box"]:
        if omit_tokens:
            raise ValueError("receptor report options contain unrequested omission provenance")
    elif any(not t.startswith("omit-incomplete-outside-box=center:") for t in omit_tokens) or len(omit_tokens) > 1:
        raise ValueError("receptor report options contain conflicting omission provenance")
    return ions


NATIVE_STRUCTURE_FIELDS = {
    "receptor": ("atom_count", "bond_count", "formal_charge_sum", "dropped_hetero_count"),
    "ligand": ("atom_count", "formal_charge_sum", "retained_hydrogen_count"),
}


def _native_structure_counts(report: dict, digests: dict | None) -> dict:
    """Per-role counts and formal charge from a checked report bound to verified digests.

    A role is published only with its formal_charge_sum; other absent fields stay absent.
    """
    if digests is None or report.get("schema") != NATIVE_REPORT_SCHEMA:
        return {}
    out = {}
    for role, fields in NATIVE_STRUCTURE_FIELDS.items():
        block = report[role]
        observed = {key: block[key] for key in fields if key in block}
        for key, value in observed.items():
            if not _is_int(value) or (key != "formal_charge_sum" and value < 0):
                raise ValueError(f"preparation report {role}.{key} is not a valid integer")
        if "formal_charge_sum" in observed:
            observed.update(
                {field: block[field] for name, field, _ in NATIVE_REPORT_DIGESTS if name == role})
            out[role] = observed
    return out


def _native_receipt(stage_dir: Path, policy: dict, digests: dict | None = None,
                    counts: dict | None = None) -> dict | None:
    """Per-target source identities of the opt-in decisions, from the CLI's own report.

    counts, when given, receives the structure observations from the same report read.
    """
    strict = bool(
        policy.get("ligand_stereo") or policy.get("ligand_phosphorus_stereo") or policy.get("solvent") or policy.get("sulfate")
        or policy.get("dms") or policy.get("gol_oh") or policy.get("peg")
    )
    omit = bool(policy["omit_incomplete_outside_box"])
    report = _load_native_report(stage_dir / "complex-preparation.json", policy, digests, strict)
    if report is not None and counts is not None:
        counts.update(_native_structure_counts(report, digests))
    if report is None:
        # An older CLI without the report: omission is "unknown", not a failure.
        return {"incomplete_residue_omission": _omission_receipt({})} if omit else None
    if not (strict or omit):
        rec = report.get("receptor", {})
        return _fixed_ion_receipt(rec, policy, []) if _claims_fixed_ions(rec) else None
    receipt: dict = {}
    if strict:
        if not isinstance(report, dict):
            raise ValueError("preparation report is not an object")
        rec, lig = report.get("receptor"), report.get("ligand")
        if not isinstance(rec, dict) or not isinstance(lig, dict):
            raise ValueError("preparation report lacks its receptor/ligand objects")
        if not isinstance(rec.get("options"), str) or not isinstance(lig.get("options"), str):
            raise ValueError("preparation report receptor/ligand options are not strings")
        receipt = {"receptor_options": rec["options"], "ligand_options": lig["options"]}
    if policy.get("ligand_stereo"):
        for key in ("stereo_policy", "stereo_coordinates", "observed_parity_source_atoms"):
            if key not in lig:
                raise ValueError(f"ligand report lacks {key}; opt-in stereo policy was not applied")
        if lig["stereo_policy"] != LIGAND_STEREO_POLICY or lig["stereo_coordinates"] != LIGAND_STEREO_COORDINATES:
            raise ValueError("ligand report stereo policy/coordinates are unexpected")
        if not _int_list(lig["observed_parity_source_atoms"], None, positive=True, distinct=True):
            raise ValueError("ligand report observed_parity_source_atoms is malformed")
        receipt["ligand_stereo_policy"] = lig["stereo_policy"]
        receipt["ligand_observed_parity_source_atoms"] = lig["observed_parity_source_atoms"]
    if policy.get("ligand_phosphorus_stereo"):
        expected = ("native-stereo-v2000-observed-carbon-and-neutral-oxo-pv-parity-3d-v1"
                    if policy.get("ligand_stereo") else
                    "native-stereo-v2000-observed-neutral-oxo-pv-parity-3d-v1")
        centers = lig.get("observed_phosphorus_centers")
        count = lig.get("atom_count")
        if lig.get("phosphorus_stereo_policy") != expected or not isinstance(centers, list):
            raise ValueError("ligand report phosphorus policy or centers are missing or invalid")
        if not _is_int(count) or count < 0:
            raise ValueError("ligand report atom_count is invalid")
        seen_centers = set()
        for c in centers:
            if not isinstance(c, dict):
                raise ValueError("ligand report phosphorus center is malformed")
            center = c.get("source_center")
            neighbors = c.get("source_ordered_neighbors")
            oxo, hydroxyl, hydrogen = (c.get("source_terminal_oxo"), c.get("source_hydroxyl_oxygen"), c.get("source_hydroxyl_hydrogen"))
            bridges = c.get("source_bridging_oxygens")
            prepared = c.get("prepared_center_index")
            mapped = c.get("prepared_ordered_neighbor_indices")
            raw = c.get("source_parity")
            if (not _is_pos_int(center) or center in seen_centers
                    or not _int_list(neighbors, 4, positive=True, distinct=True)
                    or neighbors != sorted(neighbors)
                    or not _int_list(bridges, 2, positive=True, distinct=True)
                    or bridges != sorted(bridges)
                    or not all(_is_pos_int(x) for x in (oxo, hydroxyl, hydrogen))
                    or len({center, *neighbors, hydrogen}) != 6
                    or {oxo, hydroxyl, *bridges} != set(neighbors)
                    or len({oxo, hydroxyl, *bridges}) != 4
                    or not _is_int(raw) or raw not in (1, 2)
                    or c.get("parity") != ("Cw" if raw == 1 else "Ccw")
                    or not _is_int(prepared) or not 0 <= prepared < count
                    or not _int_list(mapped, 4, distinct=True)
                    or any(not 0 <= x < count for x in mapped)
                    or prepared in mapped):
                raise ValueError("ligand report phosphorus center is malformed")
            seen_centers.add(center)
        receipt["ligand_phosphorus_stereo_policy"] = expected
        receipt["ligand_observed_phosphorus_centers"] = centers
    modeled = None
    if policy.get("gol_oh"):
        gol_receipt, modeled = _gol_receipt(rec)
        receipt.update(gol_receipt)
    if policy.get("solvent") or policy.get("gol_oh"):
        for key in ("retained_solvent_groups", "retained_solvent_policy", "retained_solvent_group_count"):
            if key not in rec:
                raise ValueError(f"receptor report lacks {key}; retention was not applied")
        if rec["retained_solvent_policy"] != SOLVENT_POLICY:
            raise ValueError("receptor report retained_solvent_policy is not " + SOLVENT_POLICY)
        groups, count = rec["retained_solvent_groups"], rec["retained_solvent_group_count"]
        if not _is_int(count) or not isinstance(groups, list) or count != len(groups):
            raise ValueError("receptor report retained_solvent group count does not match its groups")
        receipt["retained_solvent_policy"] = rec["retained_solvent_policy"]
        receipt["retained_solvent_group_count"] = count
        receipt["retained_solvent_groups"] = groups
        receipt["retained_solvent_hydrogen_provenance"] = _solvent_hydrogen_receipt(groups, modeled)
        if (policy.get("gol_oh") or policy.get("peg")) and receipt["retained_solvent_hydrogen_provenance"] == "unknown":
            raise ValueError("receptor report lacks solvent hydrogen provenance")
    if policy.get("sulfate"):
        receipt.update(_sulfate_receipt(rec))
        if policy.get("solvent") or policy.get("gol_oh"):
            solvent_out = {s for g in rec["retained_solvent_groups"] for s in g["output_serials"]}
            if any(s in solvent_out for g in rec["retained_sulfate_groups"] for s in g["output_serials"]):
                raise ValueError("receptor report solvent and sulfate groups share output_serials")
    if policy.get("dms"):
        receipt.update(_dms_receipt(rec, rec["options"]))
        # Retained families own disjoint output atoms and source records.
        owners = []
        if policy.get("solvent") or policy.get("gol_oh"):
            owners.append(("solvent", rec["retained_solvent_groups"]))
        if policy.get("sulfate"):
            owners.append(("sulfate", rec["retained_sulfate_groups"]))
        for label, other in owners:
            for name in ("output_serials", "source_lines"):
                used = {s for g in other for s in _group_values(g, name)}
                if any(s in used for g in rec["retained_dms_groups"] for s in _group_values(g, name)):
                    raise ValueError(f"receptor report dms and {label} groups share {name}")
    if policy.get("peg"):
        receipt.update(_peg_receipt(rec))
        owners = []
        if policy.get("solvent") or policy.get("gol_oh"):
            owners.append(("solvent", rec["retained_solvent_groups"]))
        if policy.get("sulfate"):
            owners.append(("sulfate", rec["retained_sulfate_groups"]))
        if policy.get("dms"):
            owners.append(("dms", rec["retained_dms_groups"]))
        for label, other in owners:
            other_keys = {_residue_key(g, label) for g in other}
            if any(_residue_key(g, "PEG") in other_keys for g in rec["retained_peg_groups"]):
                raise ValueError(f"receptor report peg and {label} groups share residue identity")
            for name in ("output_serials", "source_lines"):
                used = {v for g in other for v in _group_values(g, name)}
                if any(v in used for g in rec["retained_peg_groups"] for v in _group_values(g, name)):
                    raise ValueError(f"receptor report peg and {label} groups share {name}")
    if policy.get("gol_oh") or policy.get("peg"):
        ions = _new_receptor_receipt_checks(rec, policy)
        receipt.update(_fixed_ion_fields(rec, ions))
    else:
        ion_rec = report.get("receptor") if isinstance(report, dict) else None
        if _claims_fixed_ions(ion_rec):
            families = []
            for enabled, key in (
                (policy.get("solvent"), "retained_solvent_groups"),
                (policy.get("sulfate"), "retained_sulfate_groups"),
                (policy.get("dms"), "retained_dms_groups"),
            ):
                if enabled:
                    families.extend(ion_rec[key])
            receipt.update(_fixed_ion_receipt(ion_rec, policy, families))
    if omit:
        receipt["incomplete_residue_omission"] = _omission_receipt(report)
    return receipt


def help_has_switch(text: str, flag: str) -> bool:
    return re.search(r"(?<![\w-])" + re.escape(flag) + r"(?![\w-])", text) is not None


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
    missing = [f for f in needed if not help_has_switch(help_text, f)]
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


def native_policy_args(policy: dict) -> list[tuple[str, list[str]]]:
    """Policy argv tokens in the exact combined-command order, tagged by owning side.

    The same resolved policy drives prepare-complex-native and the independent
    ligand/receptor diagnostics, so options never drift between them.
    """
    out = []
    if policy["disulfides"] != "declared":
        out.append(("receptor", ["--disulfides", policy["disulfides"]]))
    if policy["hetero"] == "fixed-zinc-pdb":
        out.append(("receptor", ["--allow-fixed-zinc"]))
    elif policy["hetero"] == "fixed-divalent-pdb":
        out.append(("receptor", ["--allow-fixed-divalent-ions"]))
    if policy.get("ligand_stereo"):
        out.append(("ligand", ["--observed-v2000-carbon-stereo"]))
    if policy.get("ligand_phosphorus_stereo"):
        out.append(("ligand", ["--observed-v2000-phosphorus-stereo"]))
    if policy.get("solvent"):
        out.append(("receptor", ["--retain-edo-gol"]))
    if policy.get("sulfate"):
        out.append(("receptor", ["--retain-sulfate"]))
    if policy.get("dms"):
        out.append(("receptor", ["--retain-dms"]))
    if policy.get("gol_oh"):
        out.append(("receptor", ["--model-gol-oh"]))
    if policy.get("peg"):
        out.append(("receptor", ["--retain-peg"]))
    return out


def reference_heavy_box(mol_ref) -> dict:
    """Fixed box from the reference ligand's heavy atoms (6-decimal coordinates)."""
    conf = mol_ref.GetConformer()
    return compute_reference_box([
        tuple(round(float(v), 6) for v in (pt.x, pt.y, pt.z))
        for pt in (
            conf.GetAtomPosition(a.GetIdx())
            for a in mol_ref.GetAtoms() if a.GetAtomicNum() > 1
        )
    ])


def write_omission_box(path: Path, box: dict) -> None:
    path.write_text(
        json.dumps({"center": box["center"], "size": box["size"]}) + "\n", encoding="utf-8"
    )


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


POCKET_ARM = "meeko_pocket_v1"
STANDARD_AA = frozenset("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())


def _audit_distant_residue(key, lines, expected, box):
    """Only a strict subset of a standard amino acid, not a failed complete template."""
    name = lines[0][17:20].strip()
    atoms = {line[12:16].strip() for line in lines}
    if (name not in STANDARD_AA or len(atoms) != len(lines) or not atoms < expected
            or any(not line.startswith('ATOM  ') or line[16] != ' ' or line[17:20].strip() != name
                   or line[76:78].strip() != line[12:16].strip()[0] for line in lines)):
        raise ValueError(f"not an incomplete standard residue: {key}:{name}")
    distances = []
    for line in lines:
        xyz = pi.xyz(line)
        if not all(map(math.isfinite, xyz)):
            raise ValueError(f"nonfinite coordinates at {key}")
        distances.append(math.hypot(*(max(0., abs(x - c) - s / 2)
                                      for x, c, s in zip(xyz, box['center'], box['size'], strict=True))))
    distance = min(distances)
    if not distance > 8.0:
        raise ValueError(f"incomplete pocket residue {key}:{name} at {distance:.3f} A from box")
    return dict(residue=key, name=name, min_box_distance_A=distance,
                missing=sorted(expected - atoms), omitted_serials=[int(line[6:11]) for line in lines])


def _audit_pocket_receptor(raw_heavy, monomers, templates, box):
    groups = {}
    for line in raw_heavy:
        key = line[21].strip() + ':' + line[22:27].strip()
        groups.setdefault(key, []).append(line)
    if not monomers or not monomers.keys() <= groups.keys():
        raise ValueError('unmatched Meeko residue identifiers')
    omitted = []
    for key in sorted(groups.keys() - monomers.keys()):
        name = groups[key][0][17:20].strip()
        template = templates.residue_templates.get('HIE' if name == 'HIS' else name)
        if name not in STANDARD_AA or template is None:
            raise ValueError(f'unsupported receptor residue {key}:{name}')
        expected = {label for label, atom in zip(template.atom_names, template.mol.GetAtoms(), strict=True)
                    if atom.GetAtomicNum() > 1}
        omitted.append(_audit_distant_residue(key, groups[key], expected, box))
    return [line for key in monomers for line in groups[key]], omitted


_check_receptor_atom_types = meeko_receptor.check_atom_types


@_failure_stage(STAGE_MEEKO_RECEPTOR_PREP)
def _prepare_meeko_receptor(pdb_bytes: bytes, pocket_box=None) -> tuple[str, dict, dict, dict, dict]:
    audit = None
    if pocket_box is not None:
        def audit(heavy, monomers, templates):
            return _audit_pocket_receptor(heavy, monomers, templates, pocket_box)
    result = meeko_receptor.convert(pdb_bytes, audit=audit, rigid_macrocycles=audit is not None)
    if audit is None:
        result[-1].pop('omitted_residues')
    return result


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
    pocket=False,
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
        lig_text, lig_bonds, lig_parents, lig_serial_of, active_torsions = pi.prepare_ligand(
            mol_start_h, **({'rigid_macrocycles': True} if pocket else {})
        )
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
        shared_box = reference_heavy_box(mol_ref) if pocket else None
        rec_text, rec_bonds, rec_parents, rec_meta, rec_info = (
            _prepare_meeko_receptor(rec_bytes, shared_box) if pocket else _prepare_meeko_receptor(rec_bytes)
        )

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
                    (f"posebusters-v2 meeko_pocket_v1; rigid macrocycles; omitted distant incomplete residues="
                     f"{len(rec_info['omitted_residues'])}" if pocket else
                     "posebusters-v2 protein PDB as supplied; Meeko rigid templates"),
                    rec_parents, rec_bonds, rec_meta,
                ),
                encoding="ascii",
            )
            (stage_dir / "ligand.fdmol").write_text(
                pi.manifest_text(
                    f"{tid}-ligand", "ligand", lig_bytes_out,
                    "posebusters-v2 ligand_start_conf.sdf; RDKit AddHs; Meeko "
                    + ("rigid_macrocycles=True" if pocket else "defaults"),
                    lig_parents, lig_bonds, lig_meta,
                ),
                encoding="ascii",
            )
            box = _write_reference_and_box(
                stage_dir, tid, mol_ref, serial_to_ref,
                ref_path, rec_path, shared_box,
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
        "prep_arm": POCKET_ARM if pocket else "meeko_canonical",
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
        shared_box = reference_heavy_box(mol_ref)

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
        for _side, tokens in native_policy_args(policy):
            cmd.extend(tokens)
        if cache_dir is not None:
            cmd.extend(["--cache-dir", str(cache_dir)])
        # The box lives in private temp storage, never in the stage directory, so the
        # omission box is the exact final box without leaking an extra published file.
        with tempfile.TemporaryDirectory(prefix="fd-pb2-box-") as box_tmp:
            if policy["omit_incomplete_outside_box"]:
                box_path = Path(box_tmp) / "omit_box.json"
                write_omission_box(box_path, shared_box)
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
            prepared_sha256 = {
                fn: pi.sha256((stage_dir / fn).read_bytes())
                for fn in ("receptor.pdbqt", "receptor.fdmol", "ligand.pdbqt", "ligand.fdmol", "box.json")
            }
            files = row.get("files") or {}
            structure_counts: dict = {}
            receipt = _native_receipt(stage_dir, policy, {
                **{role: (files.get(role) or {}).get("sha256") for role in ("receptor", "start")},
                **prepared_sha256,
            }, structure_counts)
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
    if structure_counts:
        meta["native_structure_counts"] = structure_counts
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
    retain_sulfate: bool = False,
    retain_dms: bool = False,
    model_gol_oh: bool = False,
    retain_peg: bool = False,
    observed_v2000_phosphorus_stereo: bool = False,
    meeko_pocket: bool = False,
) -> dict:
    """Prepare PoseBusters v2 targets cleanly and emit a 308-row manifest retaining failures."""
    policy = resolve_native_policy(
        native_prep, infer_disulfides, omit_incomplete_outside_box, allow_fixed_zinc,
        allow_fixed_divalent_ions, observed_v2000_carbon_stereo, retain_edo_gol,
        retain_sulfate, retain_dms, model_gol_oh, retain_peg, observed_v2000_phosphorus_stereo,
    )
    if native_prep and meeko_pocket:
        raise ValueError('Meeko pocket policy requires external preparation')
    preflight = preflight_native_cli(ferrumdock_bin, policy) if native_prep else None
    pi.load_backend()
    src = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if src.get("schema") != "fd-posebusters-v2-source-v1":
        raise ValueError(f"unexpected source manifest schema: {src.get('schema')!r}")

    raw_dir = data_dir / "raw"
    targets_dir = data_dir / ("targets_native" if native_prep else "targets_pocket_v1" if meeko_pocket else "targets")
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
                    prep_meta = _prepare_one_meeko(row, raw_paths, targets_dir, ferrumdock_bin, pocket=meeko_pocket)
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
        "prep_arm": "rust_native" if native_prep else POCKET_ARM if meeko_pocket else "meeko_canonical",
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
    arms = parser.add_mutually_exclusive_group()
    arms.add_argument("--native-prep", action="store_true")
    arms.add_argument("--meeko-pocket-v1", action="store_true",
                      help="rigid macrocycles; audit omissions of incomplete standard residues >8 A from box")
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
    parser.add_argument("--observed-v2000-phosphorus-stereo", action="store_true",
                        help="native-only: admit the observed V2000 neutral oxo-P(V) stereo policy")
    parser.add_argument("--retain-edo-gol", action="store_true",
                        help="native-only: pass --retain-edo-gol (complete neutral unlinked EDO/GOL "
                             "kept as fixed receptor atoms; never omitted)")
    parser.add_argument("--retain-sulfate", action="store_true",
                        help="native-only: pass --retain-sulfate (complete standalone SO4 kept as fixed "
                             "receptor atoms; independent of --retain-edo-gol and the fixed-ion options)")
    parser.add_argument("--retain-dms", action="store_true",
                        help="native-only: pass --retain-dms (complete standalone neutral DMS kept as "
                             "fixed receptor atoms with approximate charges; independent of the other "
                             "retention options)")
    parser.add_argument("--model-gol-oh", action="store_true",
                        help="native-only: retain eligible EDO/GOL and model exactly one missing GOL OH")
    parser.add_argument("--retain-peg", action="store_true",
                        help="native-only: request independent PEG retention")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        resolve_native_policy(
            args.native_prep, args.infer_disulfides, args.omit_incomplete_outside_box,
            args.allow_fixed_zinc, args.allow_fixed_divalent_ions,
            args.observed_v2000_carbon_stereo, args.retain_edo_gol, args.retain_sulfate,
            args.retain_dms, args.model_gol_oh, args.retain_peg, args.observed_v2000_phosphorus_stereo,
        )
    except ValueError as exc:
        parser.error(str(exc))

    out_path = args.out or (
        args.data_dir / ("prepared_native_manifest.json" if args.native_prep else
                         "prepared_pocket_v1_manifest.json" if args.meeko_pocket_v1 else "prepared_manifest.json")
    )
    manifest = prepare_cohort(
        source_manifest_path=args.source_manifest.resolve(),
        archive_path=args.archive.resolve(),
        data_dir=args.data_dir.resolve(),
        ferrumdock_bin=args.ferrumdock.resolve(),
        out_manifest_path=out_path.resolve(),
        native_prep=args.native_prep,
        meeko_pocket=args.meeko_pocket_v1,
        limit=args.limit,
        cache_dir=args.cache_dir.resolve() if args.cache_dir else None,
        infer_disulfides=args.infer_disulfides,
        omit_incomplete_outside_box=args.omit_incomplete_outside_box,
        allow_fixed_zinc=args.allow_fixed_zinc,
        allow_fixed_divalent_ions=args.allow_fixed_divalent_ions,
        observed_v2000_carbon_stereo=args.observed_v2000_carbon_stereo,
        observed_v2000_phosphorus_stereo=args.observed_v2000_phosphorus_stereo,
        retain_edo_gol=args.retain_edo_gol,
        retain_sulfate=args.retain_sulfate,
        retain_dms=args.retain_dms,
        model_gol_oh=args.model_gol_oh,
        retain_peg=args.retain_peg,
    )
    print(json.dumps(manifest["summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
