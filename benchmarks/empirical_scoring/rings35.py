"""Q35 input-only ring diagnostics. Run with the Q33 chemistry environment.

Count RDKit nonaromatic rings and their unique heavy atoms. Rings sharing
atoms (including spiro junctions) form one system. For each whole-graph
automorphism, fit each system separately and take the largest system RMSD
in angstroms. Minimize this maximum over mappings so a local change stays
visible and equivalent systems cannot both match the same ring.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from strain33 import graph


BLOCKS = ("pilot1", "rest1", "pb1")
MAX_MATCHES = 4096
DISTINCT_ANGSTROM = 0.35


def ring_systems(mol):
    info = mol.GetRingInfo()
    rings = []
    systems = []
    for atoms, bonds in zip(info.AtomRings(), info.BondRings(), strict=True):
        if all(mol.GetBondWithIdx(b).GetIsAromatic() for b in bonds):
            continue
        rings.append(atoms)
        merged = set(atoms)
        for system in systems.copy():
            if merged & system:
                merged.update(system)
                systems.remove(system)
        systems.append(merged)
    return rings, [sorted(system) for system in systems]


def automorphisms(mol):
    matches = mol.GetSubstructMatches(
        mol, uniquify=False, useChirality=True, maxMatches=MAX_MATCHES + 1
    )
    if not 0 < len(matches) <= MAX_MATCHES:
        raise ValueError("missing symmetry mappings or Q33 symmetry cap exceeded")
    return np.asarray(matches, dtype=int)


def system_rmsds(reference, candidates):
    """Proper Kabsch fits for one system across all candidate mappings."""
    reference = reference - reference.mean(axis=0)
    candidates = candidates - candidates.mean(axis=1, keepdims=True)
    left, _, right = np.linalg.svd(candidates.swapaxes(1, 2) @ reference)
    left[np.linalg.det(left @ right) < 0, :, -1] *= -1
    residual = candidates @ (left @ right) - reference
    return np.sqrt(np.mean(np.sum(residual ** 2, axis=2), axis=1))


def characterize(entry):
    mol = graph(entry["smiles"])
    n = mol.GetNumAtoms()
    if n != mol.GetNumHeavyAtoms():
        raise ValueError("retained hydrogen in Q33 heavy atom order")
    xyz = [np.asarray(c["coords"], dtype=float) for c in entry["selected"]]
    if len(xyz) != 4 or any(x.shape != (n, 3) or not np.isfinite(x).all() for x in xyz):
        raise ValueError("expected four finite coordinate arrays in SMILES heavy atom order")

    rings, systems = ring_systems(mol)
    mappings = automorphisms(mol)
    distances = []
    for candidate in xyz[1:]:
        worst = np.zeros(len(mappings))
        for atoms in systems:
            # Ignore duplicate projections caused by off-ring symmetries.
            projected, inverse = np.unique(mappings[:, atoms], axis=0, return_inverse=True)
            rmsds = system_rmsds(xyz[0][atoms], candidate[projected])
            np.maximum(worst, rmsds[inverse.ravel()], out=worst)
        distances.append(float(worst.min()))

    distinct = max(distances) >= DISTINCT_ANGSTROM
    return {
        "ring_atoms": sum(map(len, systems)),
        "nonaromatic_rings": len(rings),
        "macrocycle": int(any(len(ring) >= 8 for ring in rings)),
        "c1": distances[0],
        "c2": distances[1],
        "c3": distances[2],
        "alternative": distances.index(max(distances)) + 1 if distinct else 1,
        "distinct_ring": int(distinct),
    }


def main(work, out):
    rows = []
    for block in BLOCKS:
        plan = json.loads((work / block / "plan.json").read_text())
        for target, entry in sorted(plan["prepared"].items()):
            try:
                rows.append(dict(target=target, block=block, **characterize(entry)))
            except ValueError as exc:
                raise ValueError(f"{block}/{target}: {exc}") from exc

    fields = ("target", "block", "ring_atoms", "nonaromatic_rings", "macrocycle",
              "c1", "c2", "c3", "alternative", "distinct_ring")
    with out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.work, args.out)
