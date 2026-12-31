#!/usr/bin/env python3
"""Leakage and similarity audit across Panel v2 dev, Panel v2 held_out, and PB2.

Compare every cross-split target pair using PDB codes, RDKit connectivity
SMILES and Murcko scaffolds, and global alignments of prepared receptor chains.
Identity counts matches over all alignment columns, including gaps. Coverage
counts paired residues over each chain's length. Any chain pair reaching 30%
identity excludes the target from the strict subset. Missing evidence also
blocks certification, including missing fields on the training side.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

try:
    from Bio.Align import PairwiseAligner
except ImportError:
    PairwiseAligner = None

try:
    import rdkit
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
except ImportError:
    rdkit = Chem = MurckoScaffold = None

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "HIP": "H",
    "HID": "H", "HIE": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T",
    "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M",
}


def pdb_code(tid: str) -> str:
    code = re.split(r"[_-]", tid.strip(), maxsplit=1)[0].lower()
    return code if re.fullmatch(r"[0-9][a-z0-9]{3}", code) else ""


def receptor_chains(pdbqt_path: Path, *, protein_only: bool = True) -> dict[str, str]:
    if not pdbqt_path.is_file():
        return {}
    return _chains(pdbqt_path.read_text(), protein_only)


def _chains(text: str, protein_only: bool) -> dict[str, str]:
    residues = {}
    for line in text.splitlines():
        # Prepared proteins can contain HETATM residues such as MSE. Keep
        # file order and use the same backbone filter on the verified bytes.
        if not (line.startswith("ATOM  ") or (protein_only and line.startswith("HETATM"))):
            continue
        chain = line[21:22]
        resnum = line[22:27].strip()
        resname = line[17:20].strip().upper()
        residues.setdefault((chain, resnum, resname), set()).add(line[12:16].strip())
    chains = {}
    modified = {"TPO": "T", "SEP": "S", "CSD": "C", "OCS": "C",
                "KCX": "K", "MLY": "K", "CME": "C"}
    for (chain, _, resname), atoms in residues.items():
        residue = AA3_TO_1.get(resname, "X")
        if protein_only and residue == "X":
            # Prepared PDBQT uses ATOM for ions and cofactors too.
            if not {"N", "CA", "C"} <= atoms:
                continue
            residue = modified.get(resname, "X")
        chains.setdefault(chain, []).append(residue)
    return {chain: "".join(seq) for chain, seq in chains.items()}


def extract_receptor_seq(pdbqt_path: Path) -> str:
    return "".join(receptor_chains(pdbqt_path, protein_only=False).values())


def extract_ligand_smiles(pdbqt_path: Path) -> str:
    if not pdbqt_path.is_file():
        return ""
    return _smiles(pdbqt_path.read_text())


def _smiles(text: str) -> str:
    for line in text.splitlines():
        if line.startswith("REMARK SMILES "):
            value = line[len("REMARK SMILES "):].strip()
            if value and value.split()[0] != "IDX":
                return value
    return ""


def ligand_keys(smiles: str, sdf: Path | None = None) -> tuple[str, str, str]:
    if not smiles and not (sdf and sdf.is_file()):
        return "", "", "missing_ligand"
    if Chem is None:
        return "", "", "rdkit_unavailable"
    try:
        if smiles:
            mol = Chem.MolFromSmiles(smiles)
        else:
            with Chem.SDMolSupplier(str(sdf)) as supplier:
                mol, = supplier
        if mol is None or not mol.GetNumAtoms():
            return "", "", "invalid_ligand"
        canon = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        return canon, scaffold, ""
    except (ValueError, RuntimeError, OSError):
        return "", "", "invalid_ligand"


def canon_and_scaffold(smiles: str) -> tuple[str, str]:
    canon, scaffold, _ = ligand_keys(smiles)
    return canon, scaffold


def kmer_set(seq: str, k: int = 5) -> set[str]:
    if len(seq) < k:
        return set()
    return {seq[i : i + k] for i in range(len(seq) - k + 1)}


def load_target(entry: dict, directory: Path) -> dict:
    tid = entry.get("target_id") or entry.get("pdb_id") or entry["id"]
    chains = receptor_chains(directory / "receptor.pdbqt")
    smiles = extract_ligand_smiles(directory / "ligand.pdbqt")
    canon, scaffold, error = ligand_keys(smiles, directory / "ligand.sdf")
    return {
        "target_id": tid,
        "pdb": pdb_code(entry.get("pdb_id") or tid),
        "chains": chains,
        "smiles": canon,
        "scaffold": scaffold,
        "ligand_error": error,
    }


def load_panel_v2(manifest_path: Path, targets_root: Path) -> tuple[list[dict], list[dict]]:
    data = json.loads(manifest_path.read_text())
    raw = data.get("targets") or data.get("entries") or data.get("complexes") or {}
    entries = raw.values() if isinstance(raw, dict) else raw
    splits = {"dev": [], "held_out": []}
    for entry in entries:
        split = entry.get("split")
        if split in splits:
            tid = entry.get("target_id") or entry.get("pdb_id") or entry["id"]
            splits[split].append(load_target(entry, targets_root / tid))
    return splits["dev"], splits["held_out"]


# Sorted, LF-joined target IDs (no trailing LF) from Q33's pinned source.json.
PB308_IDS_SHA256 = '1afa060af2a2c597ec4192da200bcf5a55ea3fb870a0b2b142aab6831541c3d8'


def verified_target(tid: str, paths: dict, digests: dict, identity_match: bool) -> dict:
    """Read the exact prepared inputs used for both the digest and the audit."""
    text = {}
    for kind in ('receptor', 'ligand'):
        path = paths[kind]
        data = path.read_bytes()
        if path.parent.name != tid or hashlib.sha256(data).hexdigest() != digests[kind]:
            raise ValueError(f'{tid}: {kind} identity or digest mismatch')
        text[kind] = data.decode()
    # Never substitute an unsealed SDF or certify a mismatched graph.
    canon, scaffold, error = (ligand_keys(_smiles(text['ligand'])) if identity_match
                              else ('', '', 'unresolved_ligand_identity'))
    return dict(target_id=tid, pdb=pdb_code(tid), chains=_chains(text['receptor'], True),
                smiles=canon, scaffold=scaffold, ligand_error=error)


def load_pb308(doc: dict) -> list[dict]:
    if doc.get('schema_version') != 'pb2-308-prepared-manifest-v1':
        raise ValueError('full PB2-308 prepared manifest required')
    rows = doc['targets']
    blob = json.dumps(rows, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if hashlib.sha256(blob).hexdigest() != doc['targets_sha256']:
        raise ValueError('PB2 roster digest mismatch')
    if len(rows) != 308 or doc['roster_count'] != 308 or any(
            type(r['ligand_identity_match']) is not bool for r in rows):
        raise ValueError('invalid PB2-308 roster')
    ids = '\n'.join(sorted(r['target_id'] for r in rows)).encode()
    if hashlib.sha256(ids).hexdigest() != PB308_IDS_SHA256:
        raise ValueError('PB2 target IDs differ from the frozen 308')
    unresolved = sorted(r['target_id'] for r in rows if not r['ligand_identity_match'])
    if len(unresolved) != 5 or unresolved != sorted(doc['identity_mismatch_targets']):
        raise ValueError('PB2 identity exclusions drifted')
    result = []
    for row in rows:
        tid = row['target_id']
        paths = {kind: Path(row[kind + '_pdbqt']) for kind in ('receptor', 'ligand')}
        digests = {kind: row[kind + '_sha256'] for kind in ('receptor', 'ligand')}
        result.append(verified_target(tid, paths, digests, row['ligand_identity_match']))
    return result


def load_pb2(manifest_path: Path) -> list[dict]:
    doc = json.loads(manifest_path.read_text())
    if doc.get('schema_version') == 'pb2-308-prepared-manifest-v1':
        return load_pb308(doc)
    raw = doc['targets']
    return [
        load_target(t, Path(t["target_dir"]) if t.get("target_dir") else manifest_path.parent / t["target_id"])
        for t in raw if t["prep_status"] == "prepared"
    ]


@lru_cache(maxsize=32768)
def alignment_counts(a: str, b: str) -> tuple[int, int, int]:
    """Minimize unit edit distance, breaking ties by maximizing exact matches."""
    if a == b:
        return len(a), len(a), len(a)
    # A single edit outweighs any possible difference in matches.
    scale = min(len(a), len(b)) + 1
    if PairwiseAligner is not None:
        aligner = PairwiseAligner(mode="global", match_score=1,
                                  mismatch_score=-scale, gap_score=-scale)
        score = int(aligner.score(a, b))
    else:
        previous = [-j * scale for j in range(len(b) + 1)]
        for i, left in enumerate(a, 1):
            row = [-i * scale]
            for j, right in enumerate(b, 1):
                row.append(max(previous[j - 1] + (1 if left == right else -scale),
                               previous[j] - scale, row[-1] - scale))
            previous = row
        score = previous[-1]
    negative_edits, matches = divmod(score, scale)
    columns = matches - negative_edits
    paired = len(a) + len(b) - columns
    return matches, columns, paired


def compare_sequences(train: dict, test: dict) -> dict | None:
    best = None
    for train_chain, a in sorted(train["chains"].items()):
        for test_chain, b in sorted(test["chains"].items()):
            if not a or not b:
                continue
            # Unknown residues cannot establish identity, even against each other.
            matches, columns, paired = alignment_counts(a, b.replace("X", "?"))
            identity = matches / columns
            if best is None or identity > best["identity"]:
                best = {
                    "train_chain": train_chain, "test_chain": test_chain,
                    "identity": identity, "matches": matches, "columns": columns,
                    "train_coverage": paired / len(a), "test_coverage": paired / len(b),
                }
    return best


def missing_fields(target: dict) -> list[str]:
    missing = []
    if not target["pdb"]:
        missing.append("pdb")
    if not target["smiles"]:
        missing.append(target.get("ligand_error") or "missing_ligand")
    if not target["chains"]:
        missing.append("missing_receptor")
    elif any("X" in seq or not seq for seq in target["chains"].values()):
        missing.append("unknown_residue")
    return missing


def audit_pair(train: list[dict], test: list[dict], label: str) -> dict:
    for side, rows in [('train', train), ('test', test)]:
        if len({row['target_id'] for row in rows}) != len(rows):
            raise ValueError(f'{label}: duplicate {side} target ID')
    train = sorted(train, key=lambda row: row["target_id"])
    test = sorted(test, key=lambda row: row["target_id"])
    missing_train = {r["target_id"]: fields for r in train if (fields := missing_fields(r))}
    missing_test = {r["target_id"]: fields for r in test if (fields := missing_fields(r))}
    train_incomplete = {field for fields in missing_train.values() for field in fields}
    exact_pdb, exact_smi, same_scaf = [], [], []
    seq_ge30, seq_ge50, pairs = [], [], []
    clean_pdb_smi, clean_strict = [], []
    for target in test:
        tid = target["target_id"]
        best = None
        for reference in train:
            pair = {"target_id": tid, "train_id": reference["target_id"]}
            for field, hits in (("pdb", exact_pdb), ("smiles", exact_smi), ("scaffold", same_scaf)):
                required = "smiles" if field == "scaffold" else field
                if not target[required] or not reference[required]:
                    hit = None
                else:
                    hit = bool(target[field]) and target[field] == reference[field]
                pair[field + "_match"] = hit
                if hit and tid not in hits:
                    hits.append(tid)
            seq = compare_sequences(reference, target)
            pair["sequence"] = seq
            pairs.append(pair)
            if seq and (best is None or seq["identity"] > best["identity"]):
                best = {"target_id": tid, "best_train": reference["target_id"],
                        "seq_ratio": seq["identity"], **seq}
        if best and best["identity"] >= 0.30:
            seq_ge30.append(best)
        if best and best["identity"] >= 0.50:
            seq_ge50.append(best)

        incomplete = train_incomplete.union(missing_test.get(tid, []))
        if not train or incomplete - {"missing_receptor", "unknown_residue"}:
            continue
        if tid not in exact_pdb and tid not in exact_smi:
            clean_pdb_smi.append(tid)
            if not incomplete and tid not in same_scaf and best["identity"] < 0.30:
                clean_strict.append(tid)

    return {
        "comparison": label,
        "train_count": len(train),
        "test_count": len(test),
        "missing_train": missing_train,
        "missing_test": missing_test,
        "pairs": pairs,
        "exact_pdb_overlap": exact_pdb,
        "exact_smiles_overlap": exact_smi,
        "same_murcko_scaffold": same_scaf,
        "seq_ratio_ge_0_30": seq_ge30,
        "seq_ratio_ge_0_50": seq_ge50,
        "clean_no_pdb_or_smiles_count": len(clean_pdb_smi),
        "clean_no_pdb_or_smiles_ids": clean_pdb_smi,
        "clean_strict_count": len(clean_strict),
        "clean_strict_ids": clean_strict,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-v2-manifest", type=Path, default=Path("benchmarks/panel_v2/manifest.json"))
    parser.add_argument("--panel-v2-targets", type=Path, default=Path("data/local/panel_v2/targets"))
    parser.add_argument("--pb2-manifest", type=Path, default=Path("data/local/posebusters_v2/pocket-v1-recheck/prepared_manifest.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    dev, held = load_panel_v2(args.panel_v2_manifest, args.panel_v2_targets)
    pb2 = load_pb2(args.pb2_manifest)
    report = {
        "schema": "fd-leakage-audit-v2",
        "sequence_method": "global unit edit distance, maximum matches on ties, best chain pair",
        "identity_denominator": "all alignment columns including gaps",
        "coverage_denominator": "paired residues divided by each prepared chain length",
        "rdkit_version": rdkit.__version__ if rdkit is not None else None,
        "panel_v2_dev_count": len(dev),
        "panel_v2_held_out_count": len(held),
        "pb2_count": len(pb2),
        "dev_vs_held_out": audit_pair(dev, held, "panel_v2_dev_vs_held_out"),
        "dev_vs_pb2": audit_pair(dev, pb2, "panel_v2_dev_vs_pb2"),
        "held_out_vs_pb2": audit_pair(held, pb2, "panel_v2_held_out_vs_pb2"),
    }
    # Both splits have been inspected. Exclusion against dev alone cannot
    # establish separation from the combined exposed panel.
    strict = sorted(set(report['dev_vs_pb2']['clean_strict_ids'])
                    & set(report['held_out_vs_pb2']['clean_strict_ids']))
    report['pb2_strict_against_both'] = {'count': len(strict), 'ids': strict}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")

    for k in ("dev_vs_held_out", "dev_vs_pb2"):
        s = report[k]
        print(
            f"{s['comparison']}: train={s['train_count']} test={s['test_count']} | "
            f"pdb={len(s['exact_pdb_overlap'])} smi={len(s['exact_smiles_overlap'])} "
            f"scaf={len(s['same_murcko_scaffold'])} seq>=0.30={len(s['seq_ratio_ge_0_30'])} "
            f"seq>=0.50={len(s['seq_ratio_ge_0_50'])} | clean_pdb_smi={s['clean_no_pdb_or_smiles_count']} "
            f"clean_strict={s['clean_strict_count']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
