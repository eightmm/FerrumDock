#!/usr/bin/env python3
"""Materialize and verify the expanded FerrumDock Benchmark Panel v2 dataset.

Parses the frozen 121-target provenance table recorded in
``benchmarks/results/search_policy_rebh_2026-12-07/panel_v2_manifest_summary.md``,
reuses ``benchmarks/panel_v1/prepare_panel.py`` preparation and FerrumDock checks,
and writes untracked files under ``--data-dir`` while producing a portable manifest.
"""
from __future__ import annotations

import argparse
from collections import Counter
import datetime
from importlib.metadata import version
import importlib.util
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

SCHEMA = "fd-benchmark-panel-v2"
REPO_ROOT = Path(__file__).resolve().parents[2]
PREPARE_V1_PATH = Path(__file__).resolve().parents[1] / "panel_v1" / "prepare_panel.py"
DEFAULT_SUMMARY_MD = (
    REPO_ROOT / "benchmarks" / "results" / "search_policy_rebh_2026-12-07" / "panel_v2_manifest_summary.md"
)

ROW_RE = re.compile(
    r"^\|\s*`(?P<target>[a-z0-9]{4})`\s*\|\s*`(?P<origin>[^`]+)`\s*\|\s*`(?P<split>dev|held_out)`\s*"
    r"\|\s*(?P<source_set>[^|]+?)\s*\|\s*(?P<torsions>\d+)\s*\(`(?P<stratum>[^`]+)`\)\s*"
    r"\|\s*`(?P<pocket>[^`]+)`\s*\|\s*(?P<ions>[^|]+?)\s*\|\s*(?P<rights>[^|]+?)\s*"
    r"\|\s*`(?P<pdb_prefix>[0-9a-f]{12})`\s*\|$"
)


def load_prepare_v1():
    """Load benchmarks/panel_v1/prepare_panel.py dynamically without package glue."""
    spec = importlib.util.spec_from_file_location("panel_v1_prepare_panel", PREPARE_V1_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {PREPARE_V1_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["panel_v1_prepare_panel"] = mod
    spec.loader.exec_module(mod)
    return mod


def parse_summary_specs(summary_md: Path) -> list[dict]:
    """Parse all frozen panel_v2 target specifications from panel_v2_manifest_summary.md."""
    specs: list[dict] = []
    seen: set[str] = set()
    for raw_line in summary_md.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        m = ROW_RE.match(line)
        if not m:
            continue
        target_id = m.group("target").lower()
        if target_id in seen:
            raise ValueError(f"duplicate target row in {summary_md}: {target_id}")
        seen.add(target_id)
        ions_raw = m.group("ions").strip()
        ions = [] if ions_raw in ("—", "-", "") else [x.strip() for x in ions_raw.split(",") if x.strip()]
        specs.append({
            "target_id": target_id,
            "pdb_id": target_id.upper(),
            "origin": m.group("origin"),
            "split": m.group("split"),
            "source_set": m.group("source_set").strip(),
            "expected_torsions": int(m.group("torsions")),
            "expected_stratum": m.group("stratum"),
            "expected_pocket_type": m.group("pocket"),
            "expected_ions": sorted(ions),
            "rights": m.group("rights").strip(),
            "expected_raw_pdb_sha256_prefix": m.group("pdb_prefix"),
        })
    if not specs:
        raise ValueError(f"no panel_v2 rows parsed from {summary_md}")
    return specs


def seed_cached_raw(seed_raw_dir: Path | None, raw_dir: Path) -> int:
    """Copy or hard-link already cached RCSB PDB/CCD files from seed_raw_dir into raw_dir."""
    if seed_raw_dir is None or not seed_raw_dir.is_dir():
        return 0
    copied = 0
    for src in sorted(seed_raw_dir.iterdir()):
        if not src.is_file() or src.suffix not in (".pdb", ".cif"):
            continue
        dst = raw_dir / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
            copied += 1
    return copied


def verify_existing(data_dir: Path, manifest_path: Path, prep_v1) -> int:
    """Verify prepared panel_v2 files, SHA256SUMS, and raw PDB/CCD hashes."""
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
    checked = 0
    raw_checked = 0
    for tid, info in sorted(targets.items()):
        tdir = data_dir / "targets" / tid
        if not tdir.is_dir():
            sys.exit(f"missing prepared target directory: {tdir}")
        for fname, fmeta in sorted(info["files"].items()):
            fpath = tdir / fname
            if not fpath.is_file():
                sys.exit(f"missing file: {fpath}")
            actual = prep_v1.sha256_file(fpath)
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
                got_hex = prep_v1.sha256_file(rpath)
                if got_hex != exp_hex:
                    sys.exit(f"{label} mismatch for {rpath}: expected {exp_hex}, got {got_hex}")
                raw_checked += 1
    raw_note = f", {raw_checked} raw PDB/CCD files" if check_raw else ""
    print(f"Verified {len(targets)} panel_v2 targets ({checked} prepared files{raw_note}).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path, help="Untracked data/local/panel_v2 cache root")
    parser.add_argument("--manifest", required=True, type=Path, help="Output manifest.json path")
    parser.add_argument("--ferrumdock", type=Path, help="Path to ferrumdock binary for inspect/score verification")
    parser.add_argument("--summary-md", type=Path, default=DEFAULT_SUMMARY_MD, help="Provenance table markdown path")
    parser.add_argument("--panel-v1-manifest", type=Path, default=PREPARE_V1_PATH.parent / "manifest.json",
                        help="Optional panel_v1 manifest.json for raw/CCD hash assertions on v1 subset")
    parser.add_argument("--seed-raw-dir", type=Path, help="Optional existing raw PDB/CCD dir to reuse downloads")
    parser.add_argument("--overwrite-manifest", action="store_true", help="Allow overwriting --manifest if it exists")
    parser.add_argument("--verify-only", action="store_true", help="Verify existing data-dir against manifest.json")
    args = parser.parse_args()

    prep_v1 = load_prepare_v1()
    if args.verify_only:
        return verify_existing(args.data_dir.resolve(), args.manifest.resolve(), prep_v1)

    manifest_path = args.manifest.resolve()
    if manifest_path.exists() and not args.overwrite_manifest:
        sys.exit(f"refusing to overwrite existing manifest {manifest_path}; pass --overwrite-manifest or --verify-only")
    if args.ferrumdock is None or not args.ferrumdock.is_file():
        sys.exit("--ferrumdock PATH to a built ferrumdock executable is required")

    specs = parse_summary_specs(args.summary_md.resolve())
    v1_targets = {}
    if args.panel_v1_manifest and args.panel_v1_manifest.is_file():
        v1_targets = json.loads(args.panel_v1_manifest.read_text(encoding="utf-8")).get("targets", {})

    data_dir = args.data_dir.resolve()
    raw_dir = data_dir / "raw"
    targets_dir = data_dir / "targets"
    raw_dir.mkdir(parents=True, exist_ok=True)
    targets_dir.mkdir(parents=True, exist_ok=True)
    copied_raw = seed_cached_raw(args.seed_raw_dir.resolve() if args.seed_raw_dir else None, raw_dir)
    if copied_raw:
        print(f"Seeded {copied_raw} cached raw PDB/CCD files into {raw_dir}")

    ferrumdock_bin = args.ferrumdock.resolve()
    ferrumdock_sha = prep_v1.sha256_file(ferrumdock_bin)

    selected: dict[str, dict] = {}
    exclusions: list[dict] = []
    provenance_mismatches: list[str] = []

    for spec in specs:
        slug = spec["target_id"]
        pdb_id = spec["pdb_id"]
        v1_rec = v1_targets.get(slug, {})
        try:
            rec = prep_v1.prepare_one(
                pdb_id,
                spec["source_set"],
                raw_dir,
                targets_dir,
                ferrumdock_bin,
                expected_raw_pdb_sha256=v1_rec.get("raw_pdb_sha256"),
                expected_ccd_sha256=v1_rec.get("ccd_sha256"),
            )
            prefix = spec["expected_raw_pdb_sha256_prefix"]
            if not rec["raw_pdb_sha256"].startswith(prefix):
                raise prep_v1.RejectCandidate(
                    f"raw PDB SHA-256 prefix mismatch: expected {prefix}, got {rec['raw_pdb_sha256'][:12]}",
                    "provenance_hash",
                )
            if rec["ligand"]["active_torsions"] != spec["expected_torsions"]:
                provenance_mismatches.append(
                    f"{slug}: torsions expected {spec['expected_torsions']} got {rec['ligand']['active_torsions']}"
                )
            if rec["pocket"]["pocket_type"] != spec["expected_pocket_type"]:
                provenance_mismatches.append(
                    f"{slug}: pocket expected {spec['expected_pocket_type']} got {rec['pocket']['pocket_type']}"
                )
            rec["split"] = spec["split"]
            rec["origin"] = spec["origin"]
            rec["rights"] = spec["rights"]
            selected[slug] = rec
            print(
                f"ADMISSIBLE {slug} [{spec['origin']}/{spec['split']}]: "
                f"torsions={rec['ligand']['active_torsions']} ({rec['ligand']['torsion_stratum']}), "
                f"pocket={rec['pocket']['pocket_type']}, ions={rec['receptor']['retained_ions']}"
            )
        except prep_v1.RejectCandidate as rej:
            exclusions.append({
                "target_id": slug,
                "pdb_id": pdb_id,
                "origin": spec["origin"],
                "split": spec["split"],
                "source_set": spec["source_set"],
                "stage": rej.stage,
                "reason": rej.reason,
            })
            partial = targets_dir / slug
            if partial.exists():
                shutil.rmtree(partial)
            print(f"REJECTED {slug} [{rej.stage}]: {rej.reason}")

    if provenance_mismatches:
        print(f"WARNING: {len(provenance_mismatches)} minor metadata diffs: {provenance_mismatches[:5]}")

    strata_counts = dict(sorted(Counter(r["ligand"]["torsion_stratum"] for r in selected.values()).items()))
    pocket_counts = dict(sorted(Counter(r["pocket"]["pocket_type"] for r in selected.values()).items()))
    split_counts = dict(sorted(Counter(r["split"] for r in selected.values()).items()))
    origin_counts = dict(sorted(Counter(f"{r['origin']}/{r['split']}" for r in selected.values()).items()))
    summary = {
        "total_candidates": len(specs),
        "total_selected": len(selected),
        "total_excluded": len(exclusions),
        "torsion_strata": strata_counts,
        "rigid_0_to_1_torsions": sum(1 for r in selected.values() if r["ligand"]["active_torsions"] <= 1),
        "pocket_types": pocket_counts,
        "splits": split_counts,
        "origins": origin_counts,
        "charged_ligands": sum(1 for r in selected.values() if r["ligand"]["formal_charge"] != 0),
        "multi_chain_receptors": sum(1 for r in selected.values() if r["receptor"]["chain_count"] > 1),
        "metal_adjacent_sites": sum(1 for r in selected.values() if r["receptor"]["metal_adjacent"]),
        "retained_ion_targets": sum(1 for r in selected.values() if r["receptor"]["retained_ions"]),
    }

    manifest = {
        "schema": SCHEMA,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": "fd-benchmark-panel-v2-expansion-1",
        "attribution": (
            "Structures: RCSB Protein Data Bank / wwPDB archive and CCD definitions fetched from files.rcsb.org "
            "under CC0 1.0 Public Domain Dedication (https://www.rcsb.org/pages/usage-policy)."
        ),
        "redistribution": (
            "Raw downloads (data/local/panel_v2/raw/) and prepared inputs (data/local/panel_v2/targets/) stay "
            "untracked locally under gitignored data/local/; only manifest, scripts, and reports are tracked."
        ),
        "tools": {p: version(p) for p in ("rdkit", "meeko", "scipy", "gemmi", "vina", "numpy")},
        "python": sys.version.split()[0],
        "ferrumdock_cli_sha256": ferrumdock_sha,
        "summary": summary,
        "targets": {k: selected[k] for k in sorted(selected)},
        "exclusions": exclusions,
    }

    prep_v1.write_sha256sums(data_dir, list(selected.keys()))
    if args.overwrite_manifest and manifest_path.exists():
        manifest_path.unlink()
    prep_v1.write_exclusive(manifest_path, json.dumps(manifest, indent=2) + "\n")
    print("\nPANEL V2 SUMMARY:", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
