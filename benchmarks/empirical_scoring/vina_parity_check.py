#!/usr/bin/env python3
"""Read-only fixed-pose parity check: FerrumDock baseline vs upstream Vina 1.2.7.

Evaluates the exact same prepared PDBQT/fdmol coordinates with:
  1. FerrumDock pinned baseline binary (`score-complex --mode direct --scoring vina|vinardo`)
  2. Upstream AutoDock Vina 1.2.7 Python bindings (`vina.Vina.score()`)

Separates known upstream differences (analytic vs spline lookup, unbound energy
handling, torsion normalization) from any FerrumDock regression.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_fd_score(fd_bin: Path, target_dir: Path, scoring: str) -> dict:
    cmd = [
        str(fd_bin),
        "score-complex",
        "--receptor",
        str(target_dir / "receptor.fdmol"),
        "--ligand",
        str(target_dir / "ligand.fdmol"),
        "--mode",
        "direct",
        "--scoring",
        scoring,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    out = {}
    for line in proc.stdout.splitlines():
        if " = " in line:
            k, v = line.split(" = ", 1)
            k = k.strip()
            v = v.strip()
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def run_vina_score(target_dir: Path, scoring: str) -> dict:
    from vina import Vina

    box = json.loads((target_dir / "box.json").read_text())
    v = Vina(sf_name=scoring, cpu=1, seed=42, verbosity=0)
    v.set_receptor(str(target_dir / "receptor.pdbqt"))
    v.set_ligand_from_file(str(target_dir / "ligand.pdbqt"))
    v.compute_vina_maps(center=box["center"], box_size=box["size"])
    energies = v.score(unbound_energy=0.0)
    # Vina 1.2.7: [total, inter, intra, torsion, intra_best_class, ...]
    vals = [float(x) for x in energies]
    return {
        "total": vals[0],
        "inter": vals[1],
        "intra": vals[2],
        "raw": vals,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fd-bin", type=Path, required=True)
    parser.add_argument("--fixtures-dir", type=Path, default=Path("fixtures/pdb_complexes"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    import vina

    complexes = sorted(p for p in args.fixtures_dir.iterdir() if p.is_dir() and (p / "ligand.fdmol").exists())
    if not complexes:
        print(f"error: no fixtures found in {args.fixtures_dir}", file=sys.stderr)
        return 1

    rows = []
    for cdir in complexes:
        name = cdir.name
        for scoring in ("vina", "vinardo"):
            fd = run_fd_score(args.fd_bin, cdir, scoring)
            uv = run_vina_score(cdir, scoring)
            fd_inter = fd.get("intermolecular", float("nan"))
            fd_intra = fd.get("intramolecular", float("nan"))
            fd_reported = fd.get("reported_score", fd.get("search_objective", float("nan")))
            row = {
                "complex": name,
                "scoring": scoring,
                "fd_inter": fd_inter,
                "vina_inter": uv["inter"],
                "diff_inter": fd_inter - uv["inter"],
                "fd_intra": fd_intra,
                "vina_intra": uv["intra"],
                "diff_intra": fd_intra - uv["intra"],
                "fd_reported": fd_reported,
                "vina_total_unbound0": uv["total"],
                "vina_raw": uv["raw"],
                "fd_raw": fd,
                "receptor_pdbqt_sha256": sha256_file(cdir / "receptor.pdbqt"),
                "ligand_pdbqt_sha256": sha256_file(cdir / "ligand.pdbqt"),
            }
            rows.append(row)
            print(
                f"{name:6s} {scoring:7s} | fd_inter={fd_inter:9.4f} vina_inter={uv['inter']:9.4f} "
                f"d_inter={fd_inter - uv['inter']:+8.4f} | fd_intra={fd_intra:9.4f} vina_intra={uv['intra']:9.4f} "
                f"d_intra={fd_intra - uv['intra']:+8.4f}"
            )

    payload = {
        "schema": "fd-vina-parity-check-v1",
        "fd_bin": str(args.fd_bin),
        "fd_bin_sha256": sha256_file(args.fd_bin),
        "vina_module": str(getattr(vina, "__file__", "")),
        "rows": rows,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
