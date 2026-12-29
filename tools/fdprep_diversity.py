"""Within-state, energy-bounded conformer selection. No receptor or reference pose."""
import math

POLICY = 'hybrid-maxmin-v1'
WINDOW = 10.0


def add_argument(parser):
    parser.add_argument('--conformer-pool', default=None, metavar='N|auto',
                        help='opt in to MMFF94s diversity selection: try N (1..128) or auto per state; '
                             '--conformers becomes the output limit; requires --conformer-relax mmff94s')


def budget(pool, limit, mol):
    if pool is None:
        return limit
    if pool == 'auto':
        from rdkit.Chem import rdMolDescriptors
        n = rdMolDescriptors.CalcNumRotatableBonds(mol, strict=True)
        return 16 if n < 3 else 64 if n < 6 else 128
    try:
        count = int(pool)
    except (TypeError, ValueError) as exc:
        raise ValueError('conformer-pool must be auto or an integer in 1..128') from exc
    if not limit <= count <= 128:
        raise ValueError('conformer-pool must be >= conformers and <= 128')
    return count


def descriptor(mol):
    """Build once per state; do not invent coordinates for stereo-defining H."""
    from rdkit import Chem
    from rdkit.Chem import TorsionFingerprints as tf
    graph = Chem.RemoveHs(mol)
    heavy = [a.GetIdx() for a in graph.GetAtoms() if a.GetAtomicNum() != 1]
    dense = {idx: i for i, idx in enumerate(heavy)}
    polar = [dense[a.GetIdx()] for a in graph.GetAtoms() if a.GetIdx() in dense and
             (a.GetAtomicNum() in (7, 8, 16) or a.GetFormalCharge())]
    chains, rings = tf.CalculateTorsionLists(graph)
    chains = [(qs, dev) for qs, dev in chains if all(i in dense for q in qs for i in q)]
    graph.RemoveAllConformers()
    graph.AddConformer(Chem.Conformer(graph.GetNumAtoms()))
    conf = graph.GetConformer()

    def encode(xyz):
        for idx, point in zip(heavy, xyz, strict=True):
            conf.SetAtomPosition(idx, point)
        angles = tf.CalculateTorsionAngles(graph, chains, rings)
        if not all(math.isfinite(a) for angleset, _ in angles for a in angleset):
            raise ValueError('nonfinite torsion descriptor')
        distances = sorted(math.dist(xyz[i], xyz[j]) for k, i in enumerate(polar) for j in polar[:k])
        return angles[:len(chains)], angles[len(chains):], distances
    return encode


def distance(a, b, rmsd):
    from rdkit.Chem import TorsionFingerprints as tf
    # Keep shape dominant. Ring TFD is an unsigned pucker proxy, not a ring family label.
    score = 0.5 * rmsd / (1 + rmsd)
    for left, right, weight in zip(a[:2], b[:2], (0.25, 0.125), strict=True):
        if left:
            score += weight * min(tf.CalculateTFD(left, right), 1.0)
    if a[2]:
        delta = sum(abs(x-y) for x, y in zip(a[2], b[2], strict=True)) / len(a[2])
        score += 0.125 * delta / (1 + delta)
    if not math.isfinite(score) or score < 0:
        raise ValueError('invalid conformer distance')
    return score


def select(mol, energies, coords, rmsd, limit, threshold, accepted=None):
    """Yield attempt indices. In live use only successfully exported rows become centers."""
    if len(energies) != len(coords) or not all(map(math.isfinite, energies)):
        raise ValueError('invalid conformer pool')
    if not energies:
        return
    encode = descriptor(mol)
    floor = min(energies)
    active = {i: encode(coords[i]) for i, e in enumerate(energies) if e <= floor + WINDOW}
    nearest = dict.fromkeys(active, math.inf)
    count = 0
    while active and count < limit:
        best = min(active, key=lambda i: (-nearest[i], energies[i], i))
        ref = active.pop(best)
        yield best
        if accepted is not None and not accepted(best):
            continue
        count += 1
        for i in list(active):
            d = rmsd(coords[best], coords[i])
            if not math.isfinite(d) or d < 0:
                raise ValueError('invalid conformer RMSD')
            if d < threshold:
                del active[i]
            else:
                nearest[i] = min(nearest[i], distance(ref, active[i], d))
