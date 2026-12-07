#!/usr/bin/env python3
"""Deterministic, blind builder and verifier for FerrumDock CPU benchmark panel v1.

Downloads deposited PDB structures and CCD ligand definitions only from
files.rcsb.org, filters candidates strictly by written structural/chemical
criteria without consulting any docking result, prepares receptor and ligand
fdmol-v1/PDBQT files using the pinned chemistry logic of
fixtures/pdb_complexes/prepare.py, verifies every target with the ferrumdock
CLI (inspect-prepared and score-complex), and freezes a deterministic
stratified dev / held_out split.

Example:
    /tmp/fd-panel-v1-venv/bin/python -I benchmarks/panel_v1/prepare_panel.py \
        --data-dir data/local/panel_v1 \
        --manifest benchmarks/panel_v1/manifest.json \
        --ferrumdock /path/to/ferrumdock

    python3 benchmarks/panel_v1/prepare_panel.py --verify-only \
        --data-dir data/local/panel_v1 \
        --manifest benchmarks/panel_v1/manifest.json
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path

SCHEMA = "fd-benchmark-panel-v1"
PANEL_SEED = "ferrumdock-panel-v1-2026-12-07"
ATTRIBUTION = (
    "Structures: RCSB Protein Data Bank (https://www.rcsb.org), 270 pre-registered PDB entries "
    "and Chemical Component Dictionary (CCD) definitions fetched from files.rcsb.org. "
    "PDB archive data are available under CC0 1.0 Public Domain Dedication "
    "(https://www.rcsb.org/pages/usage-policy)."
)
REDISTRIBUTION = (
    "Raw RCSB downloads (data/local/panel_v1/raw/) and generated prepared inputs "
    "(data/local/panel_v1/targets/) stay untracked locally and are not redistributed in git; "
    "only benchmarks/panel_v1/manifest.json, scripts, and documentation are committed. "
    "This attribution does not select a distribution license for the FerrumDock repository (D-015/Q-019 open)."
)
SOURCE_SET_VERSIONS = {
    "anchor": "FerrumDock fixtures/pdb_complexes check-in fixtures (10GS, 3PTB, 1STP, 1HSG)",
    "Astex Diverse": "Hartshorn et al., J. Med. Chem. 2007, 50, 726-741 (85-complex public PDB list)",
    "CASF-2016": "Su et al., J. Chem. Inf. Model. 2019, 59, 895-913 (PDBbind v2016 core 285-complex public PDB list)",
    "RCSB target series": "Named public wwPDB entries matching anchor/CASF protein families (cdk2, factor_xa, trypsin, elastase, er, ar, hiv_pr, penicillopepsin, thermolysin)",
}
PADDING = 8.0
MIN_SIZE = 20.0
CONTACT_RADIUS = 8.0
POCKET_RADIUS = 5.0
BURIAL_RADIUS = 6.0
BURIAL_NEIGHBOR_THRESHOLD = 15
BURIAL_FRACTION_CUTOFF = 0.80
MAX_RESOLUTION_ANGSTROM = 2.50
MIN_LIGAND_HEAVY_ATOMS = 6
TARGET_TOTAL_CAP = 36
PER_STRATUM_CAP = 10

SUPPORTED_METALS = frozenset({"CA", "ZN", "MG", "MN", "FE"})
STANDARD_PROTEIN_RESIDUES = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "HID", "HIE", "HIP", "CYX", "ASH", "GLH", "LYN", "MSE",
})
CRYSTAL_ADDITIVES = frozenset({
    "HOH", "DOD", "SO4", "PO4", "ACT", "ACY", "EDO", "GOL", "PEG", "PGE",
    "MPD", "DMS", "MES", "HEPES", "EPE", "TRS", "CIT", "FMT", "CL", "NA",
    "K", "BR", "IOD", "NO3", "SCN", "NH4", "BCT", "CO3", "TAR", "MLI",
    "OXL", "SUC", "PG4", "1PE", "P6G", "AZI", "CAC", "IPA", "EOH", "BME",
    "DTT", "PEO", "IMD", "TLA", "FLC", "MG8", "NH2", "BOG", "LDA", "GOL",
})
COFACTOR_RESNAMES = frozenset({
    "HEM", "HEC", "HEA", "NAD", "NAP", "NDP", "NAI", "FAD", "FMN",
    "SAM", "SAH", "COA", "PLP", "TTP", "TPP", "ADP", "ATP", "GDP", "GTP",
})
MODIFIED_POLYMER_RESNAMES = frozenset({
    "CSO", "CSD", "CME", "CSX", "OCS", "PTR", "SEP", "TPO", "KCX", "LLP",
    "ACE", "NME", "MSE", "ALY", "MLY", "M3L", "HYP", "PCA",
})

# Anchor overrides matching fixtures/pdb_complexes/prepare.py exactly.
ANCHOR_SPECS = {
    "10GS": dict(lig=("VWW", "A", 210), chains="AB", mates={}, ions=()),
    "3PTB": dict(lig=("BEN", "A", 1), chains="A", mates={}, ions=("CA",)),
    "1STP": dict(lig=("BTN", "A", 300), chains="A", mates={"B": ("A", 3)}, ions=()),
    "1HSG": dict(lig=("MK1", "B", 902), chains="AB", mates={}, ions=()),
}

# Pre-registered public RCSB candidate catalog (Astex Diverse, CASF-2016 / PDBbind core,
# PoseBusters, plus the 4 FerrumDock anchors). All candidates are evaluated blindly
# by written structural/chemical criteria without consulting any docking result.
CANDIDATES = [
    # Anchors
    ("10GS", "anchor"),
    ("3PTB", "anchor"),
    ("1STP", "anchor"),
    ("1HSG", "anchor"),
    # Rigid & low-torsion candidates (0-2 torsions, targeting several 0-1 cases)
    ("1XOZ", "Astex Diverse"),
    ("1FPU", "CASF-2016"),
    ("1GPK", "CASF-2016 / Astex"),
    ("1GPN", "CASF-2016"),
    ("1OQ5", "Astex Diverse"),
    ("1SQN", "Astex Diverse"),
    ("1M2Z", "Astex Diverse"),
    ("1G9V", "Astex Diverse"),
    ("1HNN", "Astex Diverse"),
    ("1HQ2", "Astex Diverse"),
    ("1L2S", "Astex Diverse"),
    ("1N2J", "Astex Diverse"),
    ("1OF1", "Astex Diverse"),
    ("1P2Y", "Astex Diverse"),
    ("1S3V", "Astex Diverse"),
    ("181L", "CASF-2016 / T4 lysozyme rigid"),
    ("182L", "T4 lysozyme rigid"),
    ("183L", "T4 lysozyme rigid"),
    ("184L", "T4 lysozyme rigid"),
    ("187L", "T4 lysozyme rigid"),
    ("188L", "T4 lysozyme rigid"),
    ("1A52", "CASF-2016 / ER alpha"),
    ("1ERE", "CASF-2016 / ER alpha"),
    ("2AM9", "CASF-2016 / androgen receptor"),
    ("2AMA", "CASF-2016 / androgen receptor"),
    ("1ULB", "CASF-2016 / PNP"),
    ("1B8N", "CASF-2016 / PNP"),
    ("1ADD", "CASF-2016 / ADA"),
    ("2ADA", "CASF-2016 / ADA"),
    ("1DI8", "Astex / CDK2"),
    ("1FVT", "CASF-2016 / CDK2"),
    ("1H01", "CDK2"),
    ("1H07", "CDK2"),
    ("1H08", "CDK2"),
    ("1H1P", "CDK2"),
    ("1C1B", "CASF-2016 / thrombin"),
    ("1C1E", "CASF-2016 / thrombin"),
    ("1C5N", "trypsin"),
    ("1C5O", "trypsin"),
    ("1C5P", "trypsin"),
    ("1C5Q", "trypsin"),
    ("1C5S", "CASF-2016 / uPA"),
    ("1C5X", "CASF-2016 / uPA"),
    ("1C5Z", "CASF-2016 / uPA"),
    ("1TNG", "CASF-2016 / trypsin"),
    ("1TNI", "CASF-2016 / trypsin"),
    ("1PPH", "trypsin"),
    ("1PPC", "trypsin"),
    ("1AZM", "CASF-2016 / carbonic anhydrase II"),
    ("1CIL", "CASF-2016 / carbonic anhydrase II"),
    ("1CIM", "CASF-2016 / carbonic anhydrase II"),
    ("1CIN", "CASF-2016 / carbonic anhydrase II"),
    ("1G45", "CASF-2016 / carbonic anhydrase II"),
    ("1G46", "CASF-2016 / carbonic anhydrase II"),
    ("1G48", "CASF-2016 / carbonic anhydrase II"),
    ("1G4J", "CASF-2016 / carbonic anhydrase II"),
    ("1G52", "CASF-2016 / carbonic anhydrase II"),
    ("1G53", "CASF-2016 / carbonic anhydrase II"),
    ("1G54", "CASF-2016 / carbonic anhydrase II"),
    ("1IF7", "CASF-2016 / carbonic anhydrase II"),
    ("1IF8", "CASF-2016 / carbonic anhydrase II"),
    ("1S3W", "DHFR"),
    ("1DRJ", "DHFR"),
    ("1DM2", "CASF-2016 / CDK2"),
    ("1GZ8", "CDK2"),
    ("1OI9", "CDK2"),
    ("1OIT", "CDK2"),
    ("1OIU", "CDK2"),
    ("1OIY", "CDK2"),
    ("1P2A", "CDK2"),
    ("1V1K", "CDK2"),
    ("1H1Q", "CDK2"),
    ("1H1R", "CDK2"),
    ("1H1S", "CDK2"),
    ("1UY6", "CASF-2016 / HSP90"),
    ("1UY7", "CASF-2016 / HSP90"),
    ("1UY8", "CASF-2016 / HSP90"),
    ("1UY9", "CASF-2016 / HSP90"),
    ("1UYD", "HSP90"),
    ("1UYF", "HSP90"),
    ("1UYG", "HSP90"),
    ("1UYH", "HSP90"),
    ("1UYI", "HSP90"),
    ("1UYL", "HSP90"),
    ("1E3K", "androgen receptor"),
    ("1XOW", "androgen receptor"),
    ("1T5Z", "androgen receptor"),
    ("1GS4", "androgen receptor"),
    ("1LHU", "ER"),
    ("1S9P", "ER"),
    ("1QKM", "ER"),
    ("1QKN", "ER"),
    ("1X7B", "ER"),
    ("1X7E", "ER"),
    ("1X7J", "ER"),
    ("1X7R", "ER"),
    ("1L2I", "ER"),
    ("1RBP", "retinol-binding protein"),
    ("1FEL", "retinol-binding protein"),
    ("1FEM", "retinol-binding protein"),
    ("1FEN", "retinol-binding protein"),
    ("1BM7", "retinol-binding protein"),
    ("1A42", "CASF-2016 / carbonic anhydrase II"),
    ("1AM6", "carbonic anhydrase II"),
    ("1PTB", "trypsin"),
    ("1J8A", "trypsin"),
    ("1CE5", "trypsin"),
    ("1S0Q", "trypsin"),
    ("1S0R", "trypsin"),
    ("1K1I", "trypsin"),
    ("1K1L", "trypsin"),
    ("1K1M", "trypsin"),
    ("1K1N", "trypsin"),
    ("1AVD", "avidin"),
    ("1SWE", "streptavidin"),
    ("1KIM", "thymidine kinase"),
    ("1KI2", "thymidine kinase"),
    ("1KI3", "thymidine kinase"),
    ("1KI6", "thymidine kinase"),
    ("1KI8", "thymidine kinase"),
    ("1DY4", "DHFR"),
    ("1DF8", "DHFR"),
    ("2PTN", "trypsin"),
    ("3PTN", "trypsin"),
    ("1TPO", "trypsin"),
    ("1BTY", "CASF-2016 / trypsin"),
    ("1BTZ", "trypsin"),
    ("1MTS", "trypsin"),
    ("1MTU", "trypsin"),
    ("1MTV", "trypsin"),
    ("1AZ8", "trypsin"),
    ("1G36", "trypsin"),
    ("2AYW", "trypsin"),
    ("2BZA", "trypsin"),
    ("1FKI", "FKBP12"),
    ("1FKF", "FKBP12"),
    ("1PBN", "PNP"),
    ("1A9P", "PNP"),
    ("1A9S", "PNP"),
    ("1A9T", "PNP"),
    ("1YDT", "cAMP-dependent protein kinase"),
    ("1Y6B", "Astex Diverse"),
    ("2BR1", "Astex Diverse"),
    ("1JLA", "Astex Diverse"),
    ("1EVE", "Astex Diverse"),
    ("1K3U", "Astex Diverse"),
    ("1Q4G", "Astex Diverse"),
    ("1TNH", "CASF-2016 / trypsin"),
    ("1TNJ", "CASF-2016 / trypsin"),
    ("1TNK", "CASF-2016 / trypsin"),
    ("1TNL", "CASF-2016 / trypsin"),
    ("1BN1", "CASF-2016 / carbonic anhydrase II"),
    ("1BN3", "CASF-2016 / carbonic anhydrase II"),
    ("1BN4", "CASF-2016 / carbonic anhydrase II"),
    ("1BNM", "CASF-2016 / carbonic anhydrase II"),
    ("1BNN", "CASF-2016 / carbonic anhydrase II"),
    ("1BNQ", "CASF-2016 / carbonic anhydrase II"),
    ("1BNT", "CASF-2016 / carbonic anhydrase II"),
    ("1BNU", "CASF-2016 / carbonic anhydrase II"),
    ("1BNV", "CASF-2016 / carbonic anhydrase II"),
    ("1BNW", "CASF-2016 / carbonic anhydrase II"),
    ("1CNW", "CASF-2016 / carbonic anhydrase II"),
    ("1CNX", "CASF-2016 / carbonic anhydrase II"),
    ("1CNY", "CASF-2016 / carbonic anhydrase II"),
    ("1O0H", "CASF-2016 / carbonic anhydrase II"),
    ("1A28", "CASF-2016 / progesterone receptor"),
    ("1E3G", "CASF-2016 / androgen receptor"),
    ("1FDS", "CASF-2016 / 17beta-HSD1"),
    ("1D3D", "CASF-2016 / thrombin"),
    ("1D3P", "CASF-2016 / thrombin"),
    ("1ETR", "CASF-2016 / thrombin"),
    ("1ETS", "CASF-2016 / thrombin"),
    ("1ETT", "CASF-2016 / thrombin"),
    ("1O2G", "CASF-2016 / urokinase"),
    ("1O2H", "CASF-2016 / urokinase"),
    ("1O2I", "CASF-2016 / urokinase"),
    ("1O2J", "CASF-2016 / urokinase"),
    ("1O2K", "CASF-2016 / urokinase"),
    ("1O3P", "CASF-2016 / urokinase"),
    ("1C83", "CASF-2016 / PTP1B"),
    ("1C84", "CASF-2016 / PTP1B"),
    ("1C86", "CASF-2016 / PTP1B"),
    ("1C87", "CASF-2016 / PTP1B"),
    ("1C88", "CASF-2016 / PTP1B"),
    ("1PTY", "CASF-2016 / PTP1B"),
    ("1BZC", "CASF-2016 / PTP1B"),
    ("1ECV", "CASF-2016 / PTP1B"),
    # Medium-torsion candidates (3-6 and 7-12) & cofactor/metal probes
    ("1TT1", "Astex Diverse"),
    ("1UML", "Astex Diverse"),
    ("1Z95", "Astex Diverse"),
    ("1X8D", "Astex Diverse"),
    ("1N2V", "Astex Diverse"),
    ("1T40", "Astex Diverse"),
    ("1TOW", "Astex Diverse"),
    ("1UNL", "Astex Diverse"),
    ("1V0P", "Astex Diverse"),
    ("1VCJ", "Astex Diverse"),
    ("1U1C", "Astex Diverse"),
    ("1V4S", "Astex Diverse"),
    ("1X8X", "Astex Diverse"),
    ("1Y6R", "CASF-2016"),
    ("1HP0", "Astex Diverse"),
    ("1HVY", "Astex Diverse"),
    ("1IG3", "Astex Diverse"),
    ("1OPK", "Astex Diverse"),
    ("1R1H", "Astex Diverse"),
    ("1R9O", "Astex Diverse"),
    ("1XM6", "Astex Diverse"),
    ("1BJU", "CASF-2016 / trypsin"),
    ("1BJV", "CASF-2016 / trypsin"),
    # High-torsion candidates (13+) & multi-chain / charged / metal-adjacent
    ("1YGC", "Astex Diverse"),
    ("1HVR", "CASF-2016 / HIV-1 protease"),
    ("1AJX", "CASF-2016 / HIV-1 protease"),
    ("1B6J", "HIV-1 protease"),
    ("1B6K", "HIV-1 protease"),
    ("1EBW", "HIV-1 protease"),
    ("1EBY", "HIV-1 protease"),
    ("1HXB", "HIV-1 protease"),
    ("1HXW", "CASF-2016 / HIV-1 protease"),
    ("1HPX", "CASF-2016 / HIV-1 protease"),
    ("1DMP", "CASF-2016 / HIV-1 protease"),
    ("1PRO", "CASF-2016 / HIV-1 protease"),
    ("1MES", "HIV-1 protease"),
    ("1MET", "HIV-1 protease"),
    ("1ODW", "HIV-1 protease"),
    ("1ODX", "HIV-1 protease"),
    ("1ODY", "HIV-1 protease"),
    ("1QBS", "HIV-1 protease"),
    ("1QBT", "HIV-1 protease"),
    ("1QBU", "HIV-1 protease"),
    ("1HW9", "CASF-2016 / HMG-CoA reductase"),
    ("1HWK", "CASF-2016 / HMG-CoA reductase"),
    ("1HWL", "CASF-2016 / HMG-CoA reductase"),
    ("1KVO", "Astex Diverse / phospholipase A2"),
    ("1LPZ", "Astex Diverse / Factor Xa"),
    ("1F0R", "Factor Xa"),
    ("1F0S", "Factor Xa"),
    ("2P16", "CASF-2016 / Factor Xa"),
    ("1MEU", "thermolysin"),
    ("1TMN", "CASF-2016 / thermolysin"),
    ("1TLP", "thermolysin"),
    ("1QF1", "thermolysin"),
    ("1DWC", "thrombin"),
    ("1PPK", "penicillopepsin"),
    ("1PPL", "penicillopepsin"),
    ("1PPM", "penicillopepsin"),
    ("1ELB", "elastase"),
    ("1ELC", "elastase"),
    ("4ER1", "CASF-2016 / endothiapepsin"),
    ("4ER2", "CASF-2016 / endothiapepsin"),
    ("4ER4", "CASF-2016 / endothiapepsin"),
    ("5ER1", "CASF-2016 / endothiapepsin"),
    ("5ER2", "CASF-2016 / endothiapepsin"),
    ("2ER6", "CASF-2016 / endothiapepsin"),
    ("2ER7", "CASF-2016 / endothiapepsin"),
    ("2ER9", "CASF-2016 / endothiapepsin"),
    ("3ER3", "CASF-2016 / endothiapepsin"),
    ("3ER5", "CASF-2016 / endothiapepsin"),
    ("1EPO", "CASF-2016 / endothiapepsin"),
    ("1EPP", "CASF-2016 / endothiapepsin"),
    ("1EPQ", "CASF-2016 / endothiapepsin"),
    ("1EPR", "CASF-2016 / endothiapepsin"),
    ("1LYB", "cathepsin D"),
    ("1RNE", "renin"),
    ("1SMR", "renin"),
    ("2CET", "CASF-2016 / BACE1"),
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def write_exclusive(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)


def compare_against_frozen_manifest(expected: dict, generated: dict) -> None:
    if expected.get("schema") != generated.get("schema"):
        raise ValueError(f"schema mismatch: expected {expected.get('schema')}, got {generated.get('schema')}")
    exp_targets = expected.get("targets", {})
    gen_targets = generated.get("targets", {})
    if sorted(exp_targets) != sorted(gen_targets):
        raise ValueError(
            f"target selection mismatch vs frozen manifest: "
            f"missing={sorted(set(exp_targets) - set(gen_targets))}, extra={sorted(set(gen_targets) - set(exp_targets))}"
        )
    for tid in sorted(exp_targets):
        et, gt = exp_targets[tid], gen_targets[tid]
        if et.get("split") != gt.get("split"):
            raise ValueError(f"{tid}: split mismatch expected {et.get('split')}, got {gt.get('split')}")
        if et.get("raw_pdb_sha256") != gt.get("raw_pdb_sha256"):
            raise ValueError(f"{tid}: raw_pdb_sha256 mismatch")
        if et.get("ccd_sha256") != gt.get("ccd_sha256"):
            raise ValueError(f"{tid}: ccd_sha256 mismatch")
        for fname, fmeta in et.get("files", {}).items():
            gmeta = gt.get("files", {}).get(fname)
            if not gmeta or gmeta.get("sha256") != fmeta.get("sha256"):
                raise ValueError(f"{tid}/{fname}: prepared file sha256 mismatch vs frozen manifest")


def seeded_rank_key(pdb_id: str) -> str:
    return hashlib.sha256(f"{PANEL_SEED}:{pdb_id}".encode("ascii")).hexdigest()


def torsion_stratum(active_torsions: int) -> str:
    if active_torsions <= 2:
        return "0-2"
    if active_torsions <= 6:
        return "3-6"
    if active_torsions <= 12:
        return "7-12"
    return "13+"


def download_cached(url: str, path: Path, expected_sha256: str | None = None) -> tuple[bytes, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        data = path.read_bytes()
        actual = sha256_bytes(data)
        if expected_sha256 is not None and actual != expected_sha256:
            raise ValueError(f"cached file SHA-256 mismatch for {path}: expected {expected_sha256}, got {actual}")
        stamp = datetime.datetime.fromtimestamp(
            path.stat().st_mtime, tz=datetime.timezone.utc
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
        return data, stamp
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    actual = sha256_bytes(data)
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(f"downloaded SHA-256 mismatch for {url}: expected {expected_sha256}, got {actual}")
    path.write_bytes(data)
    return data, stamp


def summarize_dropped_records(
    records: list[str],
    kept_chains: list[str],
    lig_id: tuple[str, str, int],
    retained_ions: list[str],
    retained_cofactor_keys: set[tuple[str, str, int]],
    kept_modres_keys: set[tuple[str, str, int]],
) -> dict:
    water_atoms = 0
    by_resname_chain: Counter = Counter()
    retained_ion_keys = {(l[17:20].strip(), l[21], int(l[22:26])) for l in retained_ions}
    kept_set = set(kept_chains)
    deposited_chains = {l[21] for l in records if l.startswith("ATOM")}
    dropped_protein_chains = sorted(deposited_chains - kept_set)
    for l in records:
        if not l.startswith("HETATM"):
            continue
        rname = l[17:20].strip()
        ch = l[21]
        key = (rname, ch, int(l[22:26]))
        if key == lig_id or key in retained_ion_keys or key in retained_cofactor_keys or key in kept_modres_keys:
            continue
        if rname in ("HOH", "DOD"):
            water_atoms += 1
        else:
            by_resname_chain[f"{rname}:{ch}"] += 1
    return {
        "water_atoms": water_atoms,
        "by_resname_chain": dict(sorted(by_resname_chain.items())),
        "dropped_protein_chains": dropped_protein_chains,
    }


def xyz(line: str) -> tuple[float, float, float]:
    return (float(line[30:38]), float(line[38:46]), float(line[46:54]))


def pdbqt_atoms(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith(("ATOM", "HETATM"))]


def parse_resolution(lines: list[str]) -> float | None:
    for line in lines:
        if line.startswith("REMARK   2 RESOLUTION."):
            after = line.split("RESOLUTION.", 1)[1]
            for token in after.split():
                try:
                    return float(token)
                except ValueError:
                    continue
    return None


def parse_modres(lines: list[str]) -> set[tuple[str, str, int]]:
    mods: set[tuple[str, str, int]] = set()
    for line in lines:
        if line.startswith("MODRES "):
            try:
                mods.add((line[12:15].strip(), line[16], int(line[18:22])))
            except ValueError:
                continue
    return mods


def parse_missing_residues(lines: list[str]) -> set[tuple[str, int]]:
    missing: set[tuple[str, int]] = set()
    for line in lines:
        if line.startswith("REMARK 465 "):
            parts = line.split()
            if len(parts) == 5 and parts[-1].lstrip("-").isdigit():
                missing.add((parts[3], int(parts[4])))
    return missing


def parse_missing_atoms(lines: list[str]) -> set[tuple[str, int]]:
    missing: set[tuple[str, int]] = set()
    for line in lines:
        if line.startswith("REMARK 470 "):
            parts = line.split()
            if len(parts) >= 5 and parts[4].lstrip("-").isdigit():
                missing.add((parts[3], int(parts[4])))
    return missing


def parse_biomt(lines: list[str], number: int) -> list[list[float]]:
    rows: dict[int, list[float]] = {}
    for line in lines:
        if line.startswith("REMARK 350   BIOMT"):
            fields = line.split()
            if int(fields[3]) == number:
                rows[int(fields[2][-1])] = [float(v) for v in fields[4:8]]
    return [rows[i] for i in (1, 2, 3)]


def apply_operator(line: str, matrix: list[list[float]], chain: str) -> str:
    p = xyz(line)
    q = [sum(row[i] * p[i] for i in range(3)) + row[3] for row in matrix]
    coords = "".join(f"{v + 0.0:8.3f}" for v in q)
    return line[:21] + chain + line[22:30] + coords + line[54:]


def parse_link_residues(lines: list[str]) -> list[tuple[tuple[str, str, int], tuple[str, str, int]]]:
    links = []
    for line in lines:
        if line.startswith("LINK  "):
            try:
                res1 = line[17:20].strip()
                ch1 = line[21]
                seq1 = int(line[22:26])
                res2 = line[47:50].strip()
                ch2 = line[51]
                seq2 = int(line[52:56])
                links.append(((res1, ch1, seq1), (res2, ch2, seq2)))
            except ValueError:
                continue
    return links


def contacts(ligand_lines: list[str], protein_lines: list[str], radius: float = CONTACT_RADIUS) -> dict:
    result: dict[str, dict[str, float]] = {}
    ligand = [xyz(l) for l in ligand_lines if l[76:78].strip() != "H"]
    for line in protein_lines:
        if line[76:78].strip() == "H":
            continue
        d = min(math.dist(xyz(line), p) for p in ligand)
        if d <= radius:
            residues = result.setdefault(line[21], {})
            key = line[17:27]
            residues[key] = min(d, residues.get(key, d))
    return {
        chain: {"residues": len(r), "min_distance_angstrom": round(min(r.values()), 3)}
        for chain, r in sorted(result.items())
    }


class RejectCandidate(Exception):
    def __init__(self, reason: str, stage: str = "filter"):
        super().__init__(reason)
        self.reason = reason
        self.stage = stage


def run_ferrumdock_checks(ferrumdock_bin: Path, target_dir: Path) -> dict:
    for role in ("receptor.fdmol", "ligand.fdmol"):
        res = subprocess.run(
            [str(ferrumdock_bin), "inspect-prepared", str(target_dir / role)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if res.returncode != 0:
            msg = (res.stderr or res.stdout).strip().splitlines()[:3]
            raise RejectCandidate(f"inspect-prepared {role} failed: {' | '.join(msg)}", "cli_inspect")

    crystal_scores = {}
    for profile in ("vina", "vinardo"):
        res = subprocess.run(
            [
                str(ferrumdock_bin),
                "score-complex",
                "--receptor",
                str(target_dir / "receptor.fdmol"),
                "--ligand",
                str(target_dir / "ligand.fdmol"),
                "--scoring",
                profile,
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if res.returncode != 0:
            msg = (res.stderr or res.stdout).strip().splitlines()[:3]
            raise RejectCandidate(f"score-complex {profile} failed: {' | '.join(msg)}", "cli_score")
        parsed: dict[str, float] = {}
        for line in res.stdout.splitlines():
            if " = " in line:
                k, v = line.split(" = ", 1)
                k = k.strip()
                if k in ("intermolecular", "intramolecular", "search_objective", "reported_score"):
                    try:
                        val = float(v.strip())
                    except ValueError:
                        raise RejectCandidate(f"non-numeric {k} in score-complex {profile}", "cli_score")
                    if not math.isfinite(val):
                        raise RejectCandidate(f"non-finite {k} in score-complex {profile}", "cli_score")
                    parsed[k] = val
        if "reported_score" not in parsed:
            raise RejectCandidate(f"missing reported_score in score-complex {profile}", "cli_score")
        crystal_scores[profile] = parsed
    return crystal_scores


def prepare_one(
    pdb_id: str,
    source_tag: str,
    raw_dir: Path,
    work_dir: Path,
    ferrumdock_bin: Path,
    expected_raw_pdb_sha256: str | None = None,
    expected_ccd_sha256: str | None = None,
) -> dict:
    import gemmi
    from importlib.metadata import version
    from meeko import MoleculePreparation, PDBQTWriterLegacy, Polymer, ResidueChemTemplates
    from rdkit import Chem
    from rdkit.Chem import rdCIPLabeler
    from rdkit.Geometry import Point3D

    ORDERS = {
        Chem.BondType.SINGLE: "single",
        Chem.BondType.DOUBLE: "double",
        Chem.BondType.TRIPLE: "triple",
        Chem.BondType.AROMATIC: "aromatic",
    }

    def manifest_text(name: str, role: str, pdbqt_bytes: bytes, options: str, parents: dict, bonds: dict) -> str:
        lines = [
            "# Generated by benchmarks/panel_v1/prepare_panel.py; see manifest.json.",
            "schema_version fdmol-v1",
            f"molecule_id {name}",
            f"role {role}",
            f"pdbqt {role}.pdbqt",
            f"input_sha256 {sha256_bytes(pdbqt_bytes)}",
            "coordinate_unit angstrom",
            "charge_unit elementary_charge",
            "preparation_tool rdkit+meeko",
            f"preparation_version rdkit-{version('rdkit')} meeko-{version('meeko')}",
            f"preparation_options {options}",
            "typing_policy vina-xs-bb64e5e-v1",
            "hydrogen_policy united-nonpolar-polar-retained",
            "bond_source authoritative-graph",
        ]
        lines += [f"atom {h} retained_parent={p}" for h, p in sorted(parents.items())]
        for (a, b), (order, rotatable) in sorted(bonds.items()):
            aromatic = str(order == "aromatic").lower()
            lines.append(f"bond {a} {b} {order} aromatic={aromatic} rotatable={str(rotatable).lower()}")
        return "\n".join(lines) + "\n"

    def graph_from(mol, serial_of: dict[int, int], rotatable=frozenset()) -> tuple[dict, dict]:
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
        for atom in mol.GetAtoms():
            if atom.GetIdx() not in serial_of:
                if atom.GetAtomicNum() != 1 or [n.GetAtomicNum() for n in atom.GetNeighbors()] != [6]:
                    raise RejectCandidate(f"unexpected atom dropped by preparation: {atom.GetSymbol()}", "prep_graph")
        return bonds, parents

    def prepare_receptor_lines(pdb_lines: list[str]):
        templates = ResidueChemTemplates.create_from_defaults()
        try:
            polymer = Polymer.from_pdb_string("\n".join(pdb_lines) + "\n", templates, MoleculePreparation())
        except Exception as exc:
            first_line = str(exc).strip().splitlines()[0] if str(exc).strip() else repr(exc)
            raise RejectCandidate(f"meeko Polymer.from_pdb_string failed: {first_line}", "prep_receptor")
        monomers = polymer.get_valid_monomers()
        if len(monomers) != len(polymer.monomers):
            bad = [
                f"{k}:{m.input_resname}"
                for k, m in polymer.monomers.items()
                if k not in monomers
            ][:5]
            raise RejectCandidate(f"meeko rejected receptor residues: {', '.join(bad)}", "prep_receptor")
        try:
            text, flexible = PDBQTWriterLegacy.write_from_polymer(polymer)
        except Exception as exc:
            raise RejectCandidate(f"meeko write_from_polymer failed: {exc}", "prep_receptor")
        if flexible:
            raise RejectCandidate("unexpected flexible residues", "prep_receptor")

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
                    raise RejectCandidate(f"receptor atom mapping failed at {key} serial {count}", "prep_receptor")
                serial_of[offsets[key] + local] = count
        if count != len(written):
            raise RejectCandidate("receptor atom count mismatch", "prep_receptor")
        bonds, parents = graph_from(editable, serial_of)
        charge = sum(a.GetFormalCharge() for a in editable.GetAtoms())
        chosen = {str(k): m.residue_template_key for k, m in monomers.items() if m.residue_template_key != m.input_resname}
        disulfides = sorted(f"{a}-{c}" for a, b, c, d in links if b == "SG" and d == "SG")
        return text, bonds, parents, dict(
            residues=len(monomers),
            formal_charge=charge,
            non_default_residue_templates=chosen,
            disulfide_bonds=disulfides,
            inter_residue_bonds=len(links),
        )

    def ligand_from_ccd(ccd_path: Path, pdb_lines: list[str]):
        block = gemmi.cif.read(str(ccd_path)).sole_block()
        atoms = block.find("_chem_comp_atom.", ["atom_id", "type_symbol", "charge", "pdbx_stereo_config"])
        bonds = block.find("_chem_comp_bond.", ["atom_id_1", "atom_id_2", "value_order"])
        table = {row.str(0): (row.str(1), int(row.str(2)), row.str(3)) for row in atoms}
        heavy = {n for n, v in table.items() if v[0] != "H"}
        deposited = {l[12:16].strip(): l for l in pdb_lines if l[76:78].strip() != "H"}
        if set(deposited) != heavy or len(deposited) != len([l for l in pdb_lines if l[76:78].strip() != "H"]):
            diff = sorted(set(deposited) ^ heavy)[:8]
            raise RejectCandidate(f"PDB/CCD heavy-atom names differ: {diff}", "prep_ligand")
        mol = Chem.RWMol()
        index = {}
        for name, line in deposited.items():
            element, charge, _ = table[name]
            atom = Chem.Atom(element.capitalize())
            atom.SetFormalCharge(charge)
            atom.SetNoImplicit(True)
            atom.SetProp("pdb_name", name)
            index[name] = mol.AddAtom(atom)
        hydrogens = Counter()
        types = {"SING": Chem.BondType.SINGLE, "DOUB": Chem.BondType.DOUBLE, "TRIP": Chem.BondType.TRIPLE}
        for row in bonds:
            a, b = row.str(0), row.str(1)
            if a in index and b in index:
                order_str = row.str(2)
                if order_str not in types:
                    raise RejectCandidate(f"unsupported CCD bond order {order_str}", "prep_ligand")
                mol.AddBond(index[a], index[b], types[order_str])
            elif a in index:
                hydrogens[a] += 1
            elif b in index:
                hydrogens[b] += 1
        for name, i in index.items():
            mol.GetAtomWithIdx(i).SetNumExplicitHs(hydrogens[name])
        mol = mol.GetMol()
        conformer = Chem.Conformer(mol.GetNumAtoms())
        for name, i in index.items():
            conformer.SetAtomPosition(i, Point3D(*xyz(deposited[name])))
        mol.AddConformer(conformer)
        try:
            Chem.SanitizeMol(mol)
            mol = Chem.AddHs(mol, addCoords=True)
            Chem.AssignStereochemistryFrom3D(mol)
            rdCIPLabeler.AssignCIPLabels(mol)
        except Exception as exc:
            raise RejectCandidate(f"RDKit ligand construction failed: {exc}", "prep_ligand")
        stereo = {}
        for name, i in index.items():
            expected = table[name][2]
            if expected in ("R", "S"):
                atom = mol.GetAtomWithIdx(i)
                observed = atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else None
                stereo[name] = {"ccd": expected, "from_crystal_3d": observed}
                if observed != expected:
                    raise RejectCandidate(f"stereocenter mismatch {name}: CCD {expected}, crystal {observed}", "prep_ligand")
        return mol, index, deposited, stereo

    def prepare_ligand_mol(mol):
        try:
            setups = MoleculePreparation().prepare(mol)
        except Exception as exc:
            raise RejectCandidate(f"meeko ligand prepare failed: {exc}", "prep_ligand")
        if len(setups) != 1:
            raise RejectCandidate(f"expected one ligand setup, got {len(setups)}", "prep_ligand")
        setup = setups[0]
        text, ok, error = PDBQTWriterLegacy.write_string(setup)
        if not ok:
            raise RejectCandidate(f"meeko ligand write_string failed: {error}", "prep_ligand")
        written = pdbqt_atoms(text)
        positions = [tuple(mol.GetConformer().GetAtomPosition(i)) for i in range(mol.GetNumAtoms())]
        kept = [a.index for a in setup.atoms if not a.is_ignore]
        if any(i is None or i < 0 or i >= len(positions) for i in kept):
            raise RejectCandidate("meeko ligand setup emitted auxiliary/pseudoatom indices (e.g. flexible ring closure)", "prep_ligand")
        serial_of = {}
        for line in written:
            matches = [i for i in kept if math.dist(xyz(line), positions[i]) < 2e-3]
            if len(matches) != 1:
                raise RejectCandidate("ambiguous ligand coordinate mapping", "prep_ligand")
            serial_of[matches[0]] = int(line[6:11])
        if len(serial_of) != len(kept) or len(written) != len(kept):
            raise RejectCandidate("ligand mapping is not one-to-one", "prep_ligand")
        rotatable = frozenset(
            frozenset(map(int, l.split()[1:3])) for l in text.splitlines() if l.startswith("BRANCH")
        )
        bonds, parents = graph_from(mol, serial_of, rotatable)
        if sum(r for _, r in bonds.values()) != len(rotatable):
            raise RejectCandidate("BRANCH edge without covalent bond", "prep_ligand")
        return text, bonds, parents, serial_of, len(rotatable)

    upper = pdb_id.upper()
    slug = pdb_id.lower()
    url = f"https://files.rcsb.org/download/{upper}.pdb"
    raw_pdb_path = raw_dir / f"{upper}.pdb"
    try:
        raw, downloaded_utc = download_cached(url, raw_pdb_path, expected_sha256=expected_raw_pdb_sha256)
    except OSError as exc:
        raise RejectCandidate(f"download failed: {exc}", "download")

    try:
        lines = raw.decode("ascii").splitlines()
    except UnicodeDecodeError:
        lines = raw.decode("utf-8", errors="replace").splitlines()

    if any(l.startswith("MODEL") for l in lines):
        raise RejectCandidate("multi-model entry", "structure_filter")

    is_anchor = upper in ANCHOR_SPECS
    resolution = parse_resolution(lines)
    if not is_anchor and (resolution is None or resolution > MAX_RESOLUTION_ANGSTROM):
        raise RejectCandidate(f"resolution {resolution} > {MAX_RESOLUTION_ANGSTROM} A", "structure_filter")

    records = [l for l in lines if l.startswith(("ATOM", "HETATM"))]
    if not records:
        raise RejectCandidate("no ATOM/HETATM records", "structure_filter")

    modres = parse_modres(lines)
    link_pairs = parse_link_residues(lines)
    protein_res_keys = {(l[17:20].strip(), l[21], int(l[22:26])) for l in records if l.startswith("ATOM")}
    covalently_linked_to_protein: set[tuple[str, str, int]] = set()
    for a_id, b_id in link_pairs:
        if a_id in protein_res_keys:
            covalently_linked_to_protein.add(b_id)
        if b_id in protein_res_keys:
            covalently_linked_to_protein.add(a_id)

    is_anchor = upper in ANCHOR_SPECS
    if is_anchor:
        spec = ANCHOR_SPECS[upper]
        resname, chain, number = spec["lig"]
        ligand_lines = [
            l for l in records
            if l[17:20].strip() == resname and l[21] == chain and int(l[22:26]) == number
        ]
        if not ligand_lines:
            raise RejectCandidate(f"anchor ligand {resname} {chain}:{number} missing", "structure_filter")
    else:
        het_groups: dict[tuple[str, str, int], list[str]] = {}
        for l in records:
            if not l.startswith("HETATM"):
                continue
            rname = l[17:20].strip()
            key = (rname, l[21], int(l[22:26]))
            if rname == "HOH" or rname in CRYSTAL_ADDITIVES or rname in STANDARD_PROTEIN_RESIDUES:
                continue
            if key in modres or rname in MODIFIED_POLYMER_RESNAMES or key in covalently_linked_to_protein:
                continue
            het_groups.setdefault(key, []).append(l)

        organic_candidates = []
        for key, group_lines in sorted(het_groups.items()):
            heavy_cnt = sum(1 for l in group_lines if l[76:78].strip() != "H")
            if heavy_cnt >= MIN_LIGAND_HEAVY_ATOMS and key[0] not in COFACTOR_RESNAMES:
                organic_candidates.append((key, group_lines))

        if not organic_candidates:
            raise RejectCandidate("no non-cofactor organic ligand >= 6 heavy atoms", "ligand_select")

        distinct_resnames = sorted({k[0] for k, _ in organic_candidates})
        if len(distinct_resnames) > 1:
            raise RejectCandidate(f"multiple distinct organic ligands: {distinct_resnames}", "ligand_select")

        selected_key, ligand_lines = organic_candidates[0]
        resname, chain, number = selected_key
        sel_pts = [xyz(l) for l in ligand_lines if l[76:78].strip() != "H"]
        for other_key, other_lines in organic_candidates[1:]:
            other_pts = [xyz(l) for l in other_lines if l[76:78].strip() != "H"]
            min_d = min(math.dist(p, q) for p in sel_pts for q in other_pts)
            if min_d <= 10.0:
                raise RejectCandidate(f"second ligand copy {other_key} within {min_d:.2f} A", "ligand_select")

    # Reject covalent ligands via LINK records to non-metal partners or close contacts (< 2.0 A).
    lig_id = (resname, chain, number)
    for a_id, b_id in link_pairs:
        if a_id == lig_id and b_id[0] not in SUPPORTED_METALS:
            raise RejectCandidate(f"covalent LINK record involving {lig_id} -> {b_id}", "covalent_check")
        if b_id == lig_id and a_id[0] not in SUPPORTED_METALS:
            raise RejectCandidate(f"covalent LINK record involving {lig_id} -> {a_id}", "covalent_check")

    lig_heavy_lines = [l for l in ligand_lines if l[76:78].strip() != "H"]
    lig_heavy_pts = [xyz(l) for l in lig_heavy_lines]
    protein_all = [l for l in records if l.startswith("ATOM")]

    if is_anchor:
        spec = ANCHOR_SPECS[upper]
        protein = [l for l in protein_all if l[21] in spec["chains"]]
        ions = [l for l in records if l.startswith("HETATM") and l[17:20].strip() in spec["ions"]]
        mates = []
        symmetry_mates = {}
        for new_chain, (src_chain, op) in spec["mates"].items():
            mat = parse_biomt(lines, op)
            mates += [apply_operator(l, mat, new_chain) for l in protein if l[21] == src_chain]
            symmetry_mates[new_chain] = {"source_chain": src_chain, "biomt_operator": op}
        kept_chains = sorted({l[21] for l in protein + mates})
        retained_ion_names = sorted({l[17:20].strip() for l in ions})
        cofactors_near_pocket = []
    else:
        chain_contacts = contacts(lig_heavy_lines, protein_all, radius=CONTACT_RADIUS)
        if not chain_contacts:
            raise RejectCandidate("no protein contacts within 8.0 A", "pocket_check")
        kept_chains = sorted(chain_contacts.keys())
        protein = [l for l in protein_all if l[21] in kept_chains]
        mates = []
        symmetry_mates = {}

        # Strict zero-altloc rule across all kept receptor chains and selected ligand.
        altlocs_scope = sum(l[16] != " " for l in protein + ligand_lines)
        if altlocs_scope:
            raise RejectCandidate(f"altloc records present in kept chains/ligand ({altlocs_scope})", "structure_filter")

        prot_heavy_pts = [xyz(l) for l in protein if l[76:78].strip() != "H"]
        if prot_heavy_pts:
            min_prot_dist = min(math.dist(p, q) for p in lig_heavy_pts for q in prot_heavy_pts)
            if min_prot_dist < 2.0:
                raise RejectCandidate(f"covalent or clashing protein contact ({min_prot_dist:.2f} A)", "covalent_check")

        missing_res = parse_missing_residues(lines)
        missing_atoms = parse_missing_atoms(lines)
        contact_res_keys: set[tuple[str, int]] = set()
        for l in protein:
            if l[76:78].strip() == "H":
                continue
            d = min(math.dist(xyz(l), p) for p in lig_heavy_pts)
            if d <= CONTACT_RADIUS:
                rseq = int(l[22:26])
                contact_res_keys.add((l[21], rseq))
                if (l[21], rseq) in missing_atoms:
                    raise RejectCandidate(f"missing heavy atoms in pocket residue {l[21]}:{rseq}", "pocket_check")
        for ch, rseq in contact_res_keys:
            for delta in (-2, -1, 0, 1, 2):
                if (ch, rseq + delta) in missing_res:
                    raise RejectCandidate(f"REMARK 465 missing residue near pocket {ch}:{rseq + delta}", "pocket_check")

        ions = []
        cofactors_near_pocket = []
        for l in records:
            if not l.startswith("HETATM"):
                continue
            rname = l[17:20].strip()
            rchain = l[21]
            rseq = int(l[22:26])
            if (rname, rchain, rseq) == lig_id:
                continue
            if rname == "HOH":
                continue
            if l[76:78].strip() == "H":
                continue
            d = min(math.dist(xyz(l), p) for p in lig_heavy_pts)
            if d <= CONTACT_RADIUS:
                if l[16] != " ":
                    raise RejectCandidate(f"altloc in pocket HETATM {rname} {rchain}:{rseq}", "structure_filter")
                if rname in CRYSTAL_ADDITIVES:
                    if d <= 4.0:
                        raise RejectCandidate(f"crystallization additive {rname} in pocket ({d:.2f} A)", "pocket_check")
                    continue
                if rname in SUPPORTED_METALS and rchain in kept_chains:
                    ions.append(l)
                else:
                    cofactors_near_pocket.append((rname, rchain, rseq, round(d, 3)))

        retained_ion_names = sorted({l[17:20].strip() for l in ions})

    receptor_input = []
    kept_modres_keys: set[tuple[str, str, int]] = set()
    for chain_id in kept_chains:
        chain_lines = [l for l in protein + mates if l[21] == chain_id]
        # Also include any kept-chain MODRES HETATMs so Meeko never silently skips a modified residue.
        if not is_anchor:
            mod_lines = [
                l for l in records
                if l.startswith("HETATM") and l[21] == chain_id
                and ((l[17:20].strip(), l[21], int(l[22:26])) in modres or l[17:20].strip() in MODIFIED_POLYMER_RESNAMES)
            ]
            if mod_lines:
                kept_modres_keys.update((l[17:20].strip(), l[21], int(l[22:26])) for l in mod_lines)
                chain_lines = sorted(chain_lines + mod_lines, key=lambda l: int(l[6:11]))
        receptor_input += chain_lines
        receptor_input.append("TER")
    receptor_input += ions
    seen_cof: set[tuple[str, str, int]] = set()
    if not is_anchor and cofactors_near_pocket:
        seen_cof = {(rname, rch, rseq) for rname, rch, rseq, _ in cofactors_near_pocket}
        for l in records:
            if l.startswith("HETATM") and (l[17:20].strip(), l[21], int(l[22:26])) in seen_cof:
                receptor_input.append(l)

    dropped_hetatms = summarize_dropped_records(records, kept_chains, lig_id, ions, seen_cof, kept_modres_keys)

    text, bonds, parents, receptor_info = prepare_receptor_lines(receptor_input)

    def heavy_set(selected: list[str]) -> Counter:
        return Counter(
            ("O" if l[12:16] == " OXT" else l[12:16].strip(), l[21], l[22:27], xyz(l))
            for l in selected
        )

    expected = [l for l in receptor_input if l != "TER" and l[76:78].strip() != "H"]
    observed = [l for l in pdbqt_atoms(text) if l[77:].strip() not in ("H", "HD")]
    if heavy_set(expected) != heavy_set(observed):
        raise RejectCandidate("receptor heavy atoms changed during preparation", "prep_receptor")

    ccd_url = f"https://files.rcsb.org/ligands/download/{resname}.cif"
    ccd_path = raw_dir / f"{resname}.cif"
    try:
        ccd_bytes, _ = download_cached(ccd_url, ccd_path, expected_sha256=expected_ccd_sha256)
    except OSError as exc:
        raise RejectCandidate(f"CCD download failed for {resname}: {exc}", "download")

    mol, name_index, deposited, stereo = ligand_from_ccd(ccd_path, ligand_lines)
    formal_charge = int(Chem.GetFormalCharge(mol))
    lig_text, lig_bonds, lig_parents, serial_of, active_torsions = prepare_ligand_mol(mol)

    stage_dir = work_dir / slug
    stage_dir.mkdir(parents=True, exist_ok=True)
    rec_pdbqt_bytes = text.encode("ascii")
    rec_fdmol_text = manifest_text(
        f"{slug}-receptor",
        "receptor",
        rec_pdbqt_bytes,
        "meeko Polymer.from_pdb_string; default ResidueChemTemplates and MoleculePreparation; rigid",
        parents,
        bonds,
    )
    lig_pdbqt_bytes = lig_text.encode("ascii")
    lig_fdmol_text = manifest_text(
        f"{slug}-ligand-{resname}",
        "ligand",
        lig_pdbqt_bytes,
        "RCSB CCD graph and protonation; RDKit AddHs addCoords; meeko MoleculePreparation defaults",
        lig_parents,
        lig_bonds,
    )
    (stage_dir / "receptor.pdbqt").write_bytes(rec_pdbqt_bytes)
    (stage_dir / "receptor.fdmol").write_text(rec_fdmol_text, encoding="ascii")
    (stage_dir / "ligand.pdbqt").write_bytes(lig_pdbqt_bytes)
    (stage_dir / "ligand.fdmol").write_text(lig_fdmol_text, encoding="ascii")

    heavy = []
    for name, i in name_index.items():
        element = mol.GetAtomWithIdx(i).GetSymbol()
        heavy.append({
            "serial": serial_of[i],
            "atom_name": name,
            "element": element,
            "coords": list(xyz(deposited[name])),
        })
    heavy.sort(key=lambda a: a["serial"])
    (stage_dir / "crystal_ligand_heavy.json").write_text(json.dumps(heavy, indent=2) + "\n", encoding="utf-8")

    low = [min(a["coords"][i] for a in heavy) for i in range(3)]
    high = [max(a["coords"][i] for a in heavy) for i in range(3)]
    box = {
        "pdb_id": upper,
        "center": [round((l + h) / 2, 4) for l, h in zip(low, high)],
        "size": [round(max(h - l + PADDING, MIN_SIZE), 4) for l, h in zip(low, high)],
        "padding_angstrom": PADDING,
        "min_size_angstrom": MIN_SIZE,
    }
    (stage_dir / "box.json").write_text(json.dumps(box, indent=2) + "\n", encoding="utf-8")

    crystal_scores = run_ferrumdock_checks(ferrumdock_bin, stage_dir)

    pocket_chains = contacts(lig_heavy_lines, protein + mates, radius=POCKET_RADIUS)
    rec_heavy_pts = [xyz(l) for l in (protein + mates) if l[76:78].strip() != "H"]
    buried_atoms = sum(
        1 for p in lig_heavy_pts
        if sum(1 for q in rec_heavy_pts if math.dist(p, q) <= BURIAL_RADIUS) >= BURIAL_NEIGHBOR_THRESHOLD
    )
    burial_fraction = round(buried_atoms / len(lig_heavy_pts), 3)
    if len(pocket_chains) >= 2:
        pocket_type = "interface"
    elif burial_fraction >= BURIAL_FRACTION_CUTOFF:
        pocket_type = "buried"
    else:
        pocket_type = "open"

    metal_adjacent = False
    for ion_line in ions:
        ion_pt = xyz(ion_line)
        if min(math.dist(ion_pt, p) for p in lig_heavy_pts) <= POCKET_RADIUS:
            metal_adjacent = True
            break

    file_hashes = {}
    for p in sorted(stage_dir.iterdir()):
        if p.is_file():
            file_hashes[p.name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}

    return {
        "target_id": slug,
        "pdb_id": upper,
        "source_set": source_tag,
        "anchor": is_anchor,
        "url": url,
        "downloaded_utc": downloaded_utc,
        "raw_pdb_sha256": sha256_bytes(raw),
        "ccd_url": ccd_url,
        "ccd_sha256": sha256_bytes(ccd_bytes),
        "resolution_angstrom": resolution,
        "seeded_rank": seeded_rank_key(upper),
        "ligand": {
            "resname": resname,
            "chain": chain,
            "resseq": number,
            "heavy_atoms": len(heavy),
            "pdbqt_atoms": len(pdbqt_atoms(lig_text)),
            "active_torsions": active_torsions,
            "torsion_stratum": torsion_stratum(active_torsions),
            "formal_charge": formal_charge,
            "stereocenters": stereo,
        },
        "receptor": {
            "kept_chains": kept_chains,
            "chain_count": len(kept_chains),
            "symmetry_mates": symmetry_mates,
            "retained_ions": retained_ion_names,
            "metal_adjacent": metal_adjacent,
            "cofactors_in_receptor": sorted({c[0] for c in cofactors_near_pocket}),
            "pdbqt_atoms": len(pdbqt_atoms(text)),
            **receptor_info,
        },
        "dropped_hetatms": dropped_hetatms,
        "pocket": {
            "pocket_type": pocket_type,
            "pocket_chains_5A": sorted(pocket_chains.keys()),
            "burial_fraction_6A": burial_fraction,
        },
        "crystal_cli_scores": crystal_scores,
        "files": file_hashes,
    }


def write_sha256sums(data_dir: Path, selected_ids: list[str]) -> None:
    lines = []
    for tid in sorted(selected_ids):
        tdir = data_dir / "targets" / tid
        for f in sorted(tdir.iterdir()):
            if f.is_file():
                rel = f.relative_to(data_dir).as_posix()
                lines.append(f"{sha256_file(f)}  {rel}")
    (data_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_existing(data_dir: Path, manifest_path: Path) -> int:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA:
        sys.exit(f"unexpected manifest schema: {manifest.get('schema')}")
    targets = manifest["targets"]
    sha_file = data_dir / "SHA256SUMS"
    if not sha_file.is_file():
        sys.exit(f"missing {sha_file}")
    expected_sums = {}
    for line in sha_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        expected_sums[rel] = digest

    raw_dir = data_dir / "raw"
    check_raw = raw_dir.is_dir()
    raw_checked = 0
    checked = 0
    for tid, info in sorted(targets.items()):
        tdir = data_dir / "targets" / tid
        if not tdir.is_dir():
            sys.exit(f"missing prepared target directory: {tdir}")
        for fname, fmeta in sorted(info["files"].items()):
            fpath = tdir / fname
            if not fpath.is_file():
                sys.exit(f"missing file: {fpath}")
            actual = sha256_file(fpath)
            if actual != fmeta["sha256"]:
                sys.exit(f"SHA-256 mismatch for {fpath}: expected {fmeta['sha256']}, got {actual}")
            rel = f"targets/{tid}/{fname}"
            if expected_sums.get(rel) != actual:
                sys.exit(f"SHA256SUMS mismatch for {rel}")
            checked += 1
        if check_raw:
            pdb_path = raw_dir / f"{info['pdb_id']}.pdb"
            ccd_path = raw_dir / f"{info['ligand']['resname']}.cif"
            for rpath, exp_hex, label in (
                (pdb_path, info["raw_pdb_sha256"], "raw_pdb_sha256"),
                (ccd_path, info["ccd_sha256"], "ccd_sha256"),
            ):
                if not rpath.is_file():
                    sys.exit(f"missing cached raw file: {rpath}")
                got_hex = sha256_file(rpath)
                if got_hex != exp_hex:
                    sys.exit(f"{label} mismatch for {rpath}: expected {exp_hex}, got {got_hex}")
                raw_checked += 1
    raw_note = f", {raw_checked} raw PDB/CCD files" if check_raw else ""
    print(f"Verified {len(targets)} targets ({checked} prepared files{raw_note}) against manifest and SHA256SUMS.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path, help="Untracked cache dir for raw and prepared files")
    parser.add_argument("--manifest", required=True, type=Path, help="Output manifest.json path")
    parser.add_argument("--ferrumdock", type=Path, help="Path to ferrumdock binary for inspect-prepared/score-complex checks")
    parser.add_argument("--expected-manifest", type=Path, help="Optional frozen manifest whose raw PDB/CCD hashes and split/files must match")
    parser.add_argument("--dry-run", action="store_true", help="Run checks in a scratch dir without modifying targets/, SHA256SUMS, or writing --manifest")
    parser.add_argument("--prune", action="store_true", help="Remove unselected/rejected target dirs inside targets/ instead of leaving existing dirs untouched")
    parser.add_argument("--verify-only", action="store_true", help="Verify existing data-dir against manifest.json, raw hashes, and SHA256SUMS")
    args = parser.parse_args()

    if args.verify_only:
        return verify_existing(args.data_dir.resolve(), args.manifest.resolve())

    manifest_path = args.manifest.resolve()
    if not args.dry_run and manifest_path.exists():
        sys.exit(
            f"refusing to overwrite existing frozen manifest {manifest_path}; "
            "pass a new --manifest path, --dry-run, or --verify-only"
        )

    expected_manifest = None
    expected_ref_path = args.expected_manifest.resolve() if args.expected_manifest else (manifest_path if args.dry_run and manifest_path.exists() else None)
    if expected_ref_path is not None:
        expected_manifest = json.loads(expected_ref_path.read_text(encoding="utf-8"))
        if expected_manifest.get("schema") != SCHEMA:
            sys.exit(f"unexpected expected-manifest schema: {expected_manifest.get('schema')}")

    if args.ferrumdock is None or not args.ferrumdock.is_file():
        sys.exit("--ferrumdock PATH to a built ferrumdock executable is required")

    from importlib.metadata import version

    data_dir = args.data_dir.resolve()
    raw_dir = data_dir / "raw"
    targets_dir = data_dir / "targets"
    raw_dir.mkdir(parents=True, exist_ok=True)
    if not args.dry_run:
        targets_dir.mkdir(parents=True, exist_ok=True)
    ferrumdock_bin = args.ferrumdock.resolve()
    ferrumdock_sha = sha256_file(ferrumdock_bin)

    expected_targets = expected_manifest.get("targets", {}) if expected_manifest else {}
    dedup_candidates: list[tuple[str, str]] = []
    seen_ids: set[str] = set()
    for p, s in CANDIDATES:
        u = p.upper()
        if u not in seen_ids:
            seen_ids.add(u)
            dedup_candidates.append((u, s))

    admissible: list[dict] = []
    exclusions: list[dict] = []
    dry_tmp = tempfile.TemporaryDirectory(prefix="fd-panel-v1-dryrun-") if args.dry_run else None
    work_dir = Path(dry_tmp.name) if dry_tmp is not None else targets_dir
    try:
        for pdb_id, source_tag in dedup_candidates:
            slug = pdb_id.lower()
            exp_rec = expected_targets.get(slug, {})
            try:
                record = prepare_one(
                    pdb_id,
                    source_tag,
                    raw_dir,
                    work_dir,
                    ferrumdock_bin,
                    expected_raw_pdb_sha256=exp_rec.get("raw_pdb_sha256"),
                    expected_ccd_sha256=exp_rec.get("ccd_sha256"),
                )
                admissible.append(record)
                print(
                    f"ADMISSIBLE {slug}: torsions={record['ligand']['active_torsions']} "
                    f"({record['ligand']['torsion_stratum']}), charge={record['ligand']['formal_charge']}, "
                    f"chains={record['receptor']['chain_count']}, pocket={record['pocket']['pocket_type']}, "
                    f"ions={record['receptor']['retained_ions']}"
                )
            except RejectCandidate as rej:
                exclusions.append({
                    "target_id": slug,
                    "pdb_id": pdb_id,
                    "source_set": source_tag,
                    "stage": rej.stage,
                    "reason": rej.reason,
                })
                partial = work_dir / slug
                if partial.exists() and (args.dry_run or args.prune):
                    shutil.rmtree(partial)
                print(f"REJECTED {slug} [{rej.stage}]: {rej.reason}")

        by_stratum: dict[str, list[dict]] = {"0-2": [], "3-6": [], "7-12": [], "13+": []}
        for rec in admissible:
            by_stratum[rec["ligand"]["torsion_stratum"]].append(rec)

        selected: dict[str, dict] = {}
        for stratum, items in by_stratum.items():
            anchors = sorted([r for r in items if r["anchor"]], key=lambda r: r["target_id"])
            others = sorted([r for r in items if not r["anchor"]], key=lambda r: (r["seeded_rank"], r["target_id"]))
            ordered = anchors + others
            keep_n = min(len(ordered), PER_STRATUM_CAP)
            for rec in ordered[:keep_n]:
                selected[rec["target_id"]] = rec
            for rec in ordered[keep_n:]:
                exclusions.append({
                    "target_id": rec["target_id"],
                    "pdb_id": rec["pdb_id"],
                    "source_set": rec["source_set"],
                    "stage": "selection_quota",
                    "reason": "stratum_quota_full_after_seeded_rank",
                })

        while len(selected) > TARGET_TOTAL_CAP:
            counts = Counter(r["ligand"]["torsion_stratum"] for r in selected.values())
            removable = [
                r for r in selected.values()
                if not r["anchor"] and counts[r["ligand"]["torsion_stratum"]] > 5
            ]
            if not removable:
                break
            removable.sort(
                key=lambda r: (counts[r["ligand"]["torsion_stratum"]], r["seeded_rank"], r["target_id"]),
                reverse=True,
            )
            drop = removable[0]
            del selected[drop["target_id"]]
            exclusions.append({
                "target_id": drop["target_id"],
                "pdb_id": drop["pdb_id"],
                "source_set": drop["source_set"],
                "stage": "selection_quota",
                "reason": "panel_total_cap_after_seeded_rank",
            })

        if not args.dry_run:
            stale = [c.name for c in targets_dir.iterdir() if c.is_dir() and c.name not in selected]
            if stale:
                if args.prune:
                    for name in sorted(stale):
                        shutil.rmtree(targets_dir / name)
                    print(f"Pruned {len(stale)} non-selected target directories (--prune).")
                else:
                    print(
                        f"WARNING: leaving {len(stale)} non-selected directory/directories untouched in "
                        f"{targets_dir} (pass --prune to remove): {sorted(stale)}"
                    )

        for stratum in ("0-2", "3-6", "7-12", "13+"):
            s_items = [r for r in selected.values() if r["ligand"]["torsion_stratum"] == stratum]
            s_anchors = [r for r in s_items if r["anchor"]]
            s_non_anchors = sorted([r for r in s_items if not r["anchor"]], key=lambda r: (r["seeded_rank"], r["target_id"]))
            n_held = min(len(s_non_anchors), max(1, round(len(s_items) / 3))) if s_non_anchors else 0
            for rec in s_anchors:
                rec["split"] = "dev"
            for idx, rec in enumerate(s_non_anchors):
                rec["split"] = "held_out" if idx < n_held else "dev"

        strata_counts = dict(sorted(Counter(r["ligand"]["torsion_stratum"] for r in selected.values()).items()))
        pocket_counts = dict(sorted(Counter(r["pocket"]["pocket_type"] for r in selected.values()).items()))
        split_counts = dict(sorted(Counter(r["split"] for r in selected.values()).items()))
        summary = {
            "total_candidates": len(dedup_candidates),
            "total_admissible": len(admissible),
            "total_selected": len(selected),
            "total_excluded": len(exclusions),
            "torsion_strata": strata_counts,
            "rigid_0_to_1_torsions": sum(1 for r in selected.values() if r["ligand"]["active_torsions"] <= 1),
            "pocket_types": pocket_counts,
            "splits": split_counts,
            "charged_ligands": sum(1 for r in selected.values() if r["ligand"]["formal_charge"] != 0),
            "multi_chain_receptors": sum(1 for r in selected.values() if r["receptor"]["chain_count"] > 1),
            "metal_adjacent_sites": sum(1 for r in selected.values() if r["receptor"]["metal_adjacent"]),
            "retained_ion_targets": sum(1 for r in selected.values() if r["receptor"]["retained_ions"]),
        }

        manifest = {
            "schema": SCHEMA,
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seed": PANEL_SEED,
            "attribution": ATTRIBUTION,
            "redistribution": REDISTRIBUTION,
            "source_set_versions": SOURCE_SET_VERSIONS,
            "selection_rules": {
                "max_resolution_angstrom": MAX_RESOLUTION_ANGSTROM,
                "anchor_resolution_exception": "anchors retained regardless of resolution (1stp is 2.60 A)",
                "anchor_gate_bypass": "4 check-in anchors use fixed ANCHOR_SPECS matching fixtures/pdb_complexes/prepare.py and bypass non-anchor resolution, auto-ligand-selection, altloc, <2A contact, and REMARK 465/470 completeness gates",
                "multi_model": "rejected",
                "altlocs": "rejected_on_kept_chains_ligand_and_pocket_hetatms",
                "covalent_ligand": "rejected_via_link_or_contact_lt_2A",
                "missing_pocket_residues": "rejected_via_remark_465_470_within_8A_or_pm2_seq",
                "unsupported_cofactor_or_metal": "passed_to_meeko_fdchem_without_silent_stripping",
                "blind_selection": "seeded_sha256_rank_without_docking_runs",
                "per_stratum_cap": PER_STRATUM_CAP,
                "total_cap": TARGET_TOTAL_CAP,
            },
            "tools": {p: version(p) for p in ("rdkit", "meeko", "scipy", "gemmi", "vina", "numpy")},
            "python": sys.version.split()[0],
            "ferrumdock_cli_sha256": ferrumdock_sha,
            "summary": summary,
            "candidates": [{"pdb_id": p, "source_set": s} for p, s in dedup_candidates],
            "targets": {k: selected[k] for k in sorted(selected)},
            "exclusions": exclusions,
        }
        if expected_manifest is not None:
            compare_against_frozen_manifest(expected_manifest, manifest)
        if args.dry_run:
            print("DRY-RUN SUMMARY:", json.dumps(summary, indent=2))
            return 0
        write_sha256sums(data_dir, list(selected.keys()))
        write_exclusive(manifest_path, json.dumps(manifest, indent=2) + "\n")
        print("\nSUMMARY:", json.dumps(summary, indent=2))
        return 0
    finally:
        if dry_tmp is not None:
            dry_tmp.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
