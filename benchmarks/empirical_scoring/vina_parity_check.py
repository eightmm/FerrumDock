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
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from numbers import Real
import tempfile
import subprocess
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_fd_score(fd_bin: Path, target_dir: Path, scoring: str, mode='direct') -> dict:
    box = json.loads((target_dir / 'box.json').read_text())
    cmd = [
        str(fd_bin),
        "score-complex",
        "--receptor",
        str(target_dir / "receptor.fdmol"),
        "--ligand",
        str(target_dir / "ligand.fdmol"),
        "--mode",
        mode,
        "--scoring",
        scoring,
        '--center', ','.join(map(str,box['center'])),
        '--size', ','.join(map(str,box['size'])),
    ]
    return fd_fields(cmd, ('intermolecular','intramolecular','reported_score'))


def fd_fields(cmd, required):
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True, timeout=180)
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
    if any(not isinstance(out.get(k),float) or not math.isfinite(out[k]) for k in required):
        raise ValueError(f'missing or invalid FerrumDock fields: {required}')
    return out


def minimize(fd_bin, target, scoring):
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [str(fd_bin),'minimize','--receptor',str(target/'receptor.fdmol'),
               '--ligand',str(target/'ligand.fdmol'),'--box-json',str(target/'box.json'),
               '--mode','direct','--scoring',scoring,'--out-dir',str(Path(tmp)/'result')]
        result = fd_fields(cmd,('initial_reported_score','final_reported_score','local_joint_evaluations'))
        result.pop('manifest',None)
        return result


@dataclass(frozen=True)
class Vina127Terms:
    operation: str
    total: float
    lig_inter: float
    flex_inter: float
    other_inter: float
    flex_intra: float
    lig_intra: float
    torsions: float
    lig_intra_best_pose: float


def parse_energies(version, scoring, operation, energies):
    if version!='1.2.7' or scoring not in ('vina','vinardo') or operation not in ('score','optimize'):
        raise ValueError(f'unsupported upstream layout: {version}/{scoring}/{operation}')
    vals = tuple(energies)
    if len(vals)!=8 or any(isinstance(x,bool) or not isinstance(x,Real) or not math.isfinite(x) for x in vals):
        raise ValueError('expected eight finite scalar components')
    return Vina127Terms(operation,*map(float,vals))


def run_vina_score(target_dir: Path, scoring: str, *, grid=False, optimize=False) -> dict:
    import vina

    box = json.loads((target_dir / "box.json").read_text())
    v = vina.Vina(sf_name=scoring, cpu=1, seed=42, verbosity=0, no_refine=grid)
    v.set_receptor(str(target_dir / "receptor.pdbqt"))
    v.set_ligand_from_file(str(target_dir / "ligand.pdbqt"))
    v.compute_vina_maps(center=box["center"], box_size=box["size"])
    operation = 'optimize' if optimize else 'score'
    # ScoreOnly cancels current intra. A zero unbound energy is not comparable.
    energies = v.optimize(max_steps=0) if optimize else v.score()
    terms = parse_energies(vina.__version__,scoring,operation,energies)
    row = dict(asdict(terms),inter=terms.lig_inter,intra=terms.lig_intra,raw=list(map(float,energies)))
    if not optimize:
        row['zero_unbound'] = asdict(parse_energies(vina.__version__,scoring,'score',v.score(unbound_energy=0.0)))
    return row


# Fixed before evaluating B1/R0: four B0 fixtures, not universal error bounds.
FIELDS = ('diff_inter','diff_intra','diff_total','diff_torsions','diff_grid_inter','diff_grid_total','diff_local')
LIMITS = {'vina':(.011,.001,.006,.0045,.23,.13,.35),
          'vinardo':(.005,.002,.004,.0015,.25,.15,.24)}


def validate_fixture(row, target):
    reference = json.loads((target / (row['scoring']+'_reference.json')).read_text())
    if reference['vina_version']!='1.2.7' or reference['sf_name']!=row['scoring']:
        raise ValueError('reference provenance mismatch')
    if reference['score_only']!=row['vina_raw']:
        raise ValueError('upstream result differs from deposited reference')
    return [field for field,limit in zip(FIELDS,LIMITS[row['scoring']],strict=True)
            if not math.isfinite(row[field]) or abs(row[field])>limit]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fd-bin", type=Path, required=True)
    parser.add_argument("--fixtures-dir", type=Path, default=Path("fixtures/pdb_complexes"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument('--check-fixtures',action='store_true',help='require all four pinned fixtures and B0 calibration limits')
    args = parser.parse_args()

    import vina

    complexes = sorted(p for p in args.fixtures_dir.iterdir() if p.is_dir() and (p / "ligand.fdmol").exists())
    if not complexes:
        print(f"error: no fixtures found in {args.fixtures_dir}", file=sys.stderr)
        return 1

    if args.check_fixtures and [c.name for c in complexes]!=['10gs','1hsg','1stp','3ptb']:
        parser.error('require exactly the four registered Vina fixtures')
    rows = []
    for cdir in complexes:
        name = cdir.name
        for scoring in ("vina", "vinardo"):
            fd = run_fd_score(args.fd_bin, cdir, scoring)
            uv = run_vina_score(cdir, scoring)
            fd_inter = fd['intermolecular']
            fd_intra = fd['intramolecular']
            fd_reported = fd['reported_score']
            grid = run_fd_score(args.fd_bin,cdir,scoring,'grid')
            upstream_grid = run_vina_score(cdir,scoring,grid=True)
            upstream_opt = run_vina_score(cdir,scoring,optimize=True)
            local = minimize(args.fd_bin,cdir,scoring)
            if not math.isclose(local['initial_reported_score'],fd_reported,abs_tol=1e-9,rel_tol=0):
                raise ValueError('minimizer did not start at the scored pose')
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
                'vina_total_unbound0': uv['zero_unbound']['total'],
                'vina_score_only': uv,
                'diff_total': fd_reported-uv['total'],
                'diff_torsions': fd_reported-fd_inter-uv['torsions'],
                'fd_grid': grid, 'vina_grid': upstream_grid,
                'diff_grid_inter': grid['intermolecular']-upstream_grid['inter'],
                'diff_grid_total': grid['reported_score']-upstream_grid['total'],
                'fd_local': local, 'vina_local': upstream_opt,
                'diff_local':local['final_reported_score']-upstream_opt['total'],
                'input_sha256':{p:sha256_file(cdir/p) for p in ('box.json','ligand.fdmol','receptor.fdmol')},
                "vina_raw": uv["raw"],
                "fd_raw": fd,
                "receptor_pdbqt_sha256": sha256_file(cdir / "receptor.pdbqt"),
                "ligand_pdbqt_sha256": sha256_file(cdir / "ligand.pdbqt"),
            }
            if args.check_fixtures:
                row['failed_checks'] = validate_fixture(row,cdir)
            rows.append(row)
            print(
                f"{name:6s} {scoring:7s} | fd_inter={fd_inter:9.4f} vina_inter={uv['inter']:9.4f} "
                f"d_inter={fd_inter - uv['inter']:+8.4f} | fd_intra={fd_intra:9.4f} vina_intra={uv['intra']:9.4f} "
                f"d_intra={fd_intra - uv['intra']:+8.4f}"
            )

    payload = {
        "schema": "fd-vina-parity-check-v2",
        'vina_version':vina.__version__, 'seed':42,
        "fd_bin": str(args.fd_bin),
        "fd_bin_sha256": sha256_file(args.fd_bin),
        "vina_module": str(getattr(vina, "__file__", "")),
        "rows": rows,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(payload,indent=2,allow_nan=False)+'\n'
        with args.out.open('x') as stream:
            stream.write(text)
    return int(any(row.get('failed_checks') for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
