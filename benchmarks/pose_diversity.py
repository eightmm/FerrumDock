"""Final-output pose diversity of two equal-depth ordered FerrumDock poses.pdbqt files.

Direct receptor-frame heavy-atom RMSD with no alignment or symmetry. This measures
the returned poses only, not search-space diversity or pose quality.
"""
import math
from itertools import combinations

try:  # repository-root package loading (``benchmarks.pose_diversity``)
    from . import compare_engines as ce
except ImportError:  # script directory on sys.path
    import compare_engines as ce

DEPTH = 9
CUTOFF = 2.0
MAX_DEPTH = 50  # bounds the O(depth^2) pairwise RMSD work and matrix


def _heavy_poses(path, depth):
    """Heavy-atom view of every model in the file (identity is validated file-wide)."""
    poses = ce.parse_poses(path)
    for atoms, _ in poses:  # every model, including those beyond ``depth``
        for serial, ((name, ad_type), _) in atoms.items():
            if serial <= 0 or not name or ce.ad_type_element(ad_type) is None:
                raise ValueError(f"{path}: invalid atom serial/name/AD type at serial {serial}")
    if len(poses) < depth:
        raise ValueError(f"{path}: {len(poses)} poses, need {depth}")
    return [{i: v for i, v in atoms.items() if ce.ad_type_element(v[0][1]) != "H"}
            for atoms, _ in poses]


def _rmsd(a, b, serials):
    try:
        value = math.sqrt(sum(math.dist(a[i][1], b[i][1]) ** 2 for i in serials) / len(serials))
    except OverflowError:
        value = math.inf
    if not math.isfinite(value):
        raise ValueError("nonfinite pose distance")
    return value


def _arm(poses, other, serials, cutoff):
    n = len(poses)
    own = [[0.0] * n for _ in range(n)]
    for i, j in combinations(range(n), 2):
        own[i][j] = own[j][i] = _rmsd(poses[i], poses[j], serials)
    reps = []
    for i in range(n):
        if all(own[i][k] >= cutoff for k in reps):
            reps.append(i)
    return {
        "mean_pairwise_rmsd": sum(own[i][j] for i, j in combinations(range(n), 2)) / (n * (n - 1) / 2),
        "mean_nearest_neighbor_rmsd": sum(min(d for j, d in enumerate(row) if j != i)
                                          for i, row in enumerate(own)) / n,
        "representatives": len(reps),
        "representatives_distinct_from_other": sum(
            all(_rmsd(poses[i], q, serials) >= cutoff for q in other) for i in reps),
    }


def pose_diversity(path_a, path_b, depth=DEPTH, cutoff=CUTOFF):
    """Per-arm diversity of the first ``depth`` poses of each file; ``a`` and ``b`` keys."""
    if isinstance(depth, bool) or not isinstance(depth, int) or not 2 <= depth <= MAX_DEPTH:
        raise ValueError(f"depth must be an integer in 2..{MAX_DEPTH}")
    if isinstance(cutoff, bool) or not isinstance(cutoff, (int, float)):
        raise ValueError("cutoff must be positive and finite")
    try:
        cutoff = float(cutoff)
    except OverflowError:
        raise ValueError("cutoff must be positive and finite") from None
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("cutoff must be positive and finite")
    a, b = _heavy_poses(path_a, depth), _heavy_poses(path_b, depth)
    first = a[0]
    serials = sorted(first)
    if not serials:
        raise ValueError("no heavy atoms")
    for pose in a + b:
        if set(pose) != set(serials):
            raise ValueError("heavy serial set differs; explicit external atom mapping required")
        for i in serials:
            if pose[i][0] != first[i][0]:
                raise ValueError(f"atom name/type mismatch at serial {i}")
    a, b = a[:depth], b[:depth]
    return {"depth": depth, "cutoff_angstrom": cutoff,
            "a": _arm(a, b, serials, cutoff), "b": _arm(b, a, serials, cutoff)}
