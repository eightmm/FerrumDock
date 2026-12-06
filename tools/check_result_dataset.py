#!/usr/bin/env python3
"""Independently cross-read a Rust-generated 3PTB preview using PyArrow."""
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq


def check(binary, temp):
    fixture = Path(__file__).resolve().parents[1] / "fixtures/pdb_complexes/3ptb"
    legacy = temp / "legacy"
    dataset = temp / "dataset"
    subprocess.run([
        binary, "dock", "--receptor", fixture / "receptor.fdmol",
        "--ligand", fixture / "ligand.fdmol", "--box-json", fixture / "box.json",
        "--out-dir", legacy, "--parquet-dir", dataset, "--cpu-threads", "1",
        "--seed", "42", "--exhaustiveness", "2", "--mc-steps", "2",
        "--local-evals", "48", "--spacing", "1", "--num-modes", "2",
    ], check=True)
    manifest = json.loads((dataset / "manifest.json").read_bytes())
    assert manifest["schema"] == "fd-single-dock-parquet-preview-1"
    assert len(manifest["tables"]) == 4
    chunk = dataset / "chunks" / manifest["chunk_id"]
    tables = {}
    for entry in manifest["tables"]:
        name = entry["table"]
        path = chunk / f"{name}.parquet"
        assert entry["bytes"] == path.stat().st_size
        assert entry["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        table = pq.ParquetFile(path)
        assert entry["rows"] == table.metadata.num_rows
        assert table.schema_arrow.metadata[b"fd.run_id"].decode() == manifest["run_id"]
        tables[name] = table
    assert set(tables) == {"molecules", "conformers", "tasks", "poses"}
    task, = tables["tasks"].read().to_pylist()
    assert task["status"] == "completed"
    geometries = {r["conformer_id"]: r for r in tables["conformers"].read().to_pylist()}
    molecules = {r["prepared_id"]: r for r in tables["molecules"].read().to_pylist()}
    for role in ["receptor", "ligand"]:
        g = geometries[task[f"{role}_conformer_id"]]
        topology = molecules[g["prepared_id"]]
        for ext in ["fdmol", "pdbqt"]:
            assert g[ext] == (fixture / f"{role}.{ext}").read_bytes()
            assert hashlib.sha256(g[ext]).hexdigest() == g[ext + "_sha256"]
        assert topology["role"] == role
        assert len(topology["atoms"]) == g["atom_count"] == topology["atom_count"]
        assert len(g["coordinates_xyz"]) == 3 * g["atom_count"]
    poses = tables["poses"]
    assert pa.types.is_list(poses.schema_arrow.field("coordinates_xyz").type)
    assert poses.schema_arrow.field("coordinates_xyz").type.value_type == pa.float64()
    scores = poses.read(columns=["rank", "candidate_id", "reported_score"]).to_pylist()
    with (legacy / "scores.tsv").open() as f:
        old = list(csv.DictReader(f, delimiter="\t"))
    assert len(scores) == task["retained_count"] == len(old) > 0
    for row, other in zip(scores, old):
        assert row["rank"] == int(other["rank"])
        assert row["candidate_id"] == int(other["candidate_id"])
        assert f"{row['reported_score']:.6f}" == other["reported_score"]
    for batch in poses.iter_batches(batch_size=1, columns=[
            "ligand_conformer_id", "receptor_conformer_id", "coordinates_xyz"]):
        row, = batch.to_pylist()
        for role in ["receptor", "ligand"]:
            assert row[f"{role}_conformer_id"] == task[f"{role}_conformer_id"]
        coords = row["coordinates_xyz"]
        assert len(coords) == 3 * geometries[row["ligand_conformer_id"]]["atom_count"]
        assert all(math.isfinite(v) for v in coords)
    print(f"PyArrow {pa.__version__}: verified all four tables and {len(scores)} finalized poses")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: check_result_dataset.py PATH_TO_FERRUMDOCK")
    with tempfile.TemporaryDirectory() as root:
        check(Path(sys.argv[1]).resolve(), Path(root))
