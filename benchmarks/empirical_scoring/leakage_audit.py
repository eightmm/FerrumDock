#!/usr/bin/env python3
"""Leakage and similarity audit across Panel v2 dev, Panel v2 held_out, and PB2.

Audits:
  1. Exact PDB ID overlap (normalized 4-char PDB code).
  2. Ligand canonical SMILES & RDKit Murcko scaffold overlap (when SMILES/SDF available).
  3. Receptor residue-sequence similarity via 5-mer Jaccard + SequenceMatcher
     over PDBQT chain residue sequences (flagging >= 30% and >= 50% identity).

Outputs JSON report listing clean (non-overlapping) target sets so held-out / PB2
evaluations can be reported both overall and strictly leakage-free.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
from pathlib import Path

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "HIP": "H",
    "HID": "H", "HIE": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T",
    "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M",
}


def pdb_code(tid: str) -> str:
    return tid.split("_", 1)[0].lower()


def extract_receptor_seq(pdbqt_path: Path) -> str:
    seen = set()
    seq = []
    if not pdbqt_path.exists():
        return ""
    for line in pdbqt_path.read_text().splitlines():
        if not line.startswith("ATOM  "):
            continue
        chain = line[21:22]
        resnum = line[22:27].strip()
        key = (chain, resnum)
        if key in seen:
            continue
        seen.add(key)
        resname = line[17:20].strip().upper()
        seq.append(AA3_TO_1.get(resname, "X"))
    return "".join(seq)


def extract_ligand_smiles(pdbqt_path: Path) -> str:
    if not pdbqt_path.exists():
        return ""
    for line in pdbqt_path.read_text().splitlines():
        if line.startswith("REMARK SMILES "):
            return line[len("REMARK SMILES "):].strip()
    return ""


def canon_and_scaffold(smiles: str) -> tuple[str, str]:
    if not smiles:
        return ("", "")
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return ("", "")
        canon = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        return (canon, scaf)
    except Exception:
        return (smiles, "")


def kmer_set(seq: str, k: int = 5) -> set[str]:
    if len(seq) < k:
        return set()
    return {seq[i : i + k] for i in range(len(seq) - k + 1)}


def load_panel_v2(manifest_path: Path, targets_root: Path) -> tuple[list[dict], list[dict]]:
    data = json.loads(manifest_path.read_text())
    raw_targets = data.get("targets") or data.get("entries") or data.get("complexes") or {}
    entries = list(raw_targets.values()) if isinstance(raw_targets, dict) else raw_targets
    dev, held = [], []
    for e in entries:
        tid = e.get("target_id") or e.get("pdb_id") or e.get("id")
        split = e.get("split")
        tdir = targets_root / tid
        if not tdir.exists():
            continue
        rec_seq = extract_receptor_seq(tdir / "receptor.pdbqt")
        smi = extract_ligand_smiles(tdir / "ligand.pdbqt")
        canon, scaf = canon_and_scaffold(smi)
        rec = {
            "target_id": tid,
            "pdb": pdb_code(tid),
            "seq": rec_seq,
            "kmers": kmer_set(rec_seq),
            "smiles": canon,
            "scaffold": scaf,
        }
        if split == "dev":
            dev.append(rec)
        elif split == "held_out":
            held.append(rec)
    return dev, held


def load_pb2(manifest_path: Path) -> list[dict]:
    raw = json.loads(manifest_path.read_text())["targets"]
    out = []
    for t in raw:
        if t["prep_status"] != "prepared":
            continue
        tid = t["target_id"]
        tdir = Path(t["target_dir"])
        rec_seq = extract_receptor_seq(tdir / "receptor.pdbqt")
        smi = extract_ligand_smiles(tdir / "ligand.pdbqt")
        canon, scaf = canon_and_scaffold(smi)
        out.append(
            {
                "target_id": tid,
                "pdb": pdb_code(tid),
                "seq": rec_seq,
                "kmers": kmer_set(rec_seq),
                "smiles": canon,
                "scaffold": scaf,
            }
        )
    return out


def audit_pair(train: list[dict], test: list[dict], label: str) -> dict:
    train_pdbs = {r["pdb"] for r in train}
    train_smis = {r["smiles"] for r in train if r["smiles"]}
    train_scafs = {r["scaffold"] for r in train if r["scaffold"]}

    exact_pdb = []
    exact_smi = []
    same_scaf = []
    seq_ge30 = []
    seq_ge50 = []
    clean_strict = []
    clean_pdb_smi = []

    for r in test:
        p_hit = r["pdb"] in train_pdbs
        s_hit = bool(r["smiles"] and r["smiles"] in train_smis)
        sc_hit = bool(r["scaffold"] and r["scaffold"] in train_scafs)
        max_id = 0.0
        best_match = ""
        # Fast 5-mer Jaccard prefilter before exact SequenceMatcher
        cands = []
        if r["kmers"]:
            for tr in train:
                if not tr["kmers"]:
                    continue
                inter = len(r["kmers"] & tr["kmers"])
                if inter > 0:
                    j = inter / len(r["kmers"] | tr["kmers"])
                    cands.append((j, tr))
            cands.sort(key=lambda x: -x[0])
            for j, tr in cands[:5]:
                if j >= 0.05 or len(cands) <= 2:
                    ratio = difflib.SequenceMatcher(None, r["seq"], tr["seq"], autojunk=False).ratio()
                    if ratio > max_id:
                        max_id = ratio
                        best_match = tr["target_id"]
        if p_hit:
            exact_pdb.append(r["target_id"])
        if s_hit:
            exact_smi.append(r["target_id"])
        if sc_hit:
            same_scaf.append(r["target_id"])
        if max_id >= 0.30:
            seq_ge30.append({"target_id": r["target_id"], "best_train": best_match, "seq_ratio": round(max_id, 3)})
        if max_id >= 0.50:
            seq_ge50.append({"target_id": r["target_id"], "best_train": best_match, "seq_ratio": round(max_id, 3)})
        if not p_hit and not s_hit:
            clean_pdb_smi.append(r["target_id"])
        if not p_hit and not s_hit and not sc_hit and max_id < 0.30:
            clean_strict.append(r["target_id"])

    return {
        "comparison": label,
        "train_count": len(train),
        "test_count": len(test),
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
        "schema": "fd-leakage-audit-v1",
        "panel_v2_dev_count": len(dev),
        "panel_v2_held_out_count": len(held),
        "pb2_count": len(pb2),
        "dev_vs_held_out": audit_pair(dev, held, "panel_v2_dev_vs_held_out"),
        "dev_vs_pb2": audit_pair(dev, pb2, "panel_v2_dev_vs_pb2"),
        "held_out_vs_pb2": audit_pair(held, pb2, "panel_v2_held_out_vs_pb2"),
    }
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
