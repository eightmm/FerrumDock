"""Offline colony ranks of fixed hard outputs, with optional root balancing.

The score is a ranking statistic in the units of the search objective.
It makes no equilibrium or binding free-energy assumption.
"""
from collections import Counter
from dataclasses import dataclass
import math
import sys

if __package__:
    from . import steric_selection as selection
else:
    import steric_selection as selection

_require = selection._require


@dataclass(frozen=True)
class Pose:
    cid: int
    root: int
    energy: float
    points: tuple


def _real(x):
    _require(type(x) in (int, float) and -sys.float_info.max <= x <= sys.float_info.max,
             "expected a finite number")
    return float(x)


def freeze(bank, depth):
    """Take the original first K published poses, preserving missing ranks."""
    _require(type(depth) is int and 1 <= depth <= 50, "invalid depth")
    ids = bank.published[:depth]
    _require(ids and all(type(i) is int and 0 < i < 2**64 for i in ids)
             and len(set(ids)) == len(ids), "empty or repeated candidate identity")
    out = []
    for cid in ids:
        row = bank.candidates.get(cid)
        _require(isinstance(row, dict) and type(row.get("candidate_id")) is int
                 and row["candidate_id"] == cid
                 and type(row.get("current_level")) is int and row["current_level"] == 0,
                 "missing or non-hard candidate")
        root = row.get("root_id")
        _require(type(root) is int and 0 < root <= cid, "bad root")
        points = selection._coordinates(row.get("heavy_coords"), len(bank.serials))
        out.append(Pose(cid, root, _real(row.get("search_objective")), points))
    return tuple(out)


def _log_masses(poses, balanced):
    if not balanced:
        return [-math.log(len(poses))] * len(poses)
    # Split a root's unit mass over distinct snapshots, then over exact copies.
    keys = [(p.root, p.energy, p.points) for p in poses]
    copies = Counter(keys)
    unique = Counter(key[0] for key in copies)
    return [-math.log(len(unique) * unique[key[0]] * copies[key]) for key in keys]


def _penalty(a, b, sigma):
    # Use scaled norms for large distances, then divide before squaring.
    distance = math.hypot(*(math.dist(x, y) for x, y in zip(a, b, strict=True)))
    scaled = distance / math.sqrt(len(a)) / sigma
    penalty = (scaled * 0.5) * scaled
    _require(math.isfinite(penalty), "distance out of range")
    return penalty


def rank(bank, depth, *, tau=1.0, sigma=2.0, balanced=True):
    """Return (candidate ID, statistic) pairs. Ties preserve input ranks.

    Use a Selection verified by read_selection. This function never loads
    a crystal structure, a success label or any new search result.
    """
    tau, sigma = _real(tau), _real(sigma)
    _require(tau > 0 and sigma > 0 and type(balanced) is bool, "invalid colony settings")
    poses = freeze(bank, depth)
    masses = _log_masses(poses, balanced)
    origin = min(p.energy for p in poses)
    # Remove the common offset before scaling so large absolute energies
    # do not erase the log weights or require exp(-energy/tau) to fit.
    logits = [mass - (p.energy - origin) / tau for p, mass in zip(poses, masses, strict=True)]
    _require(all(map(math.isfinite, logits)), "energy range exceeds precision")
    terms = [[s] for s in logits]
    for i, p in enumerate(poses):
        for j in range(i):
            loss = _penalty(p.points, poses[j].points, sigma)
            terms[i].append(logits[j] - loss)
            terms[j].append(logits[i] - loss)
    out = []
    for p, values in zip(poses, terms, strict=True):
        peak = max(values)
        log_mass = peak + math.log(math.fsum(math.exp(v - peak) for v in values))
        correction = -tau * log_mass
        score = origin + correction
        _require(math.isfinite(score), "colony statistic out of range")
        out.append((p.cid, score, correction))
    # Use the offset-free part for comparisons even when adding the
    # common origin rounds two otherwise distinct scores to the same float.
    return tuple((cid, score) for cid, score, _ in sorted(out, key=lambda row: row[2]))
