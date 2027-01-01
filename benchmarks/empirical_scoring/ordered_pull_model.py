"""CPU model of a per-atom pull for the staged ordered pair-gradient fold.

The current replay (`ordered_add` in device/fd-cuda-kernels) scatters each
32-pair tile: all A endpoints, then all B endpoints, each in ascending lane
order. The proposal gives each atom one owning lane that pulls its staged
contributions in that same order, (tile, A before B, lane). Ascending pair
index alone, as in the block fold's incident list, is a different order.

`fold_scatter` and `fold_pull` perform real FP32 additions and can be compared
bit for bit. `census` counts are exact for this model. Its `estimated_lines`
are address arithmetic under stated assumptions, not measured traffic, and
neither predicts run time. Nothing here loads a driver or launches a kernel.
"""
import ctypes
import math

LANES = 32
U32_MAX = 2**32 - 1
PAD = U32_MAX
LINE_BYTES = 128
PAIR_BYTES, GRAD_BYTES, WORD_BYTES = 8, 16, 4  # FdIntraPairU32, FdVec3F32, u32/f32
ASSUMPTIONS = (
    'estimate, not a measurement',
    '128-byte lines; every buffer base is line-aligned; one chain at chain index 0',
    'distinct lines per warp access, summed; no cache reuse between accesses',
    'a 16-byte gradient load or store is one access; each stage plane is one access',
    'pull table: u32 slice offsets, then 32-lane column-major slices with padding',
    'padding lanes read table words but no stage words',
)


def f32(value):
    """Round to binary32. Applied to a binary64 sum of two binary32 values
    this is the correctly rounded FP32 sum, including overflow to infinity."""
    return ctypes.c_float(value).value


def check_shape(num_atoms, num_pairs):
    """Host count limits plus the u32 incident-entry limit (`block_incident_len`)."""
    if not 1 <= num_atoms <= U32_MAX:
        raise ValueError('ligand must contain 1..=u32::MAX atoms')
    if not 0 <= num_pairs <= U32_MAX:
        raise ValueError('too many intra pairs')
    if 2 * num_pairs + num_atoms + 1 > U32_MAX:
        raise ValueError('incident pair table exceeds u32')


def check_pairs(num_atoms, pairs):
    """Pair rules of the checked host. XS activity needs atom types, so it is not checked."""
    check_shape(num_atoms, len(pairs))
    seen = set()
    for a, b in pairs:
        if type(a) is not int or type(b) is not int:
            raise ValueError('intra pair atoms must be integers')
        if a == b or not 0 <= a < num_atoms or not 0 <= b < num_atoms:
            raise ValueError('intra pair atom out of range')
        key = (min(a, b), max(a, b))
        if key in seen:
            raise ValueError('duplicate intramolecular pair')
        seen.add(key)


def check_masks(num_pairs, masks):
    """One u32 per tile, bit = lane. None means every pair is nonzero."""
    full = [(1 << min(LANES, num_pairs - base)) - 1 for base in range(0, num_pairs, LANES)]
    if masks is None:
        return full
    masks = list(masks)
    if len(masks) != len(full):
        raise ValueError('expected one nonzero mask per tile')
    if any(type(m) is not int or m < 0 or m & ~valid for m, valid in zip(masks, full)):
        raise ValueError('nonzero mask sets a lane without a pair')
    return masks


def active(masks, k):
    return masks[k // LANES] >> k % LANES & 1 != 0


def nonzero_masks(grads):
    """The kernel's test: a pair is skipped only if all three components are +/-0."""
    masks = [0] * -(-len(grads) // LANES)
    for k, g in enumerate(grads):
        if any(v != 0.0 for v in g):
            masks[k // LANES] |= 1 << k % LANES
    return masks


def incident_entries(pairs):
    """Map each referenced atom to its `(k << 1) | side` entries in fold order."""
    result = {}
    for base in range(0, len(pairs), LANES):
        for side in (0, 1):
            for k in range(base, min(base + LANES, len(pairs))):
                result.setdefault(pairs[k][side], []).append(k << 1 | side)
    return result


def pull_slices(num_atoms, pairs):
    """Nonempty 32-atom slices as (slice, first table word, columns).

    Atom `32 * slice + lane` belongs to `lane`. Each column is one pull step
    with one entry or PAD per lane. Empty slices take no steps.
    """
    entries = incident_entries(pairs)
    start = -(-num_atoms // LANES) + 1
    result = []
    for index in sorted({atom // LANES for atom in entries}):
        rows = [entries.get(index * LANES + lane, []) for lane in range(LANES)]
        steps = max(map(len, rows))
        columns = [[row[s] if s < len(row) else PAD for row in rows] for s in range(steps)]
        result.append((index, start, columns))
        start += steps * LANES
    if start > U32_MAX:
        raise ValueError('padded pull table exceeds u32')
    return result


def _tile_keys(pairs, masks, base, side):
    """{lane: atom} for the lanes that present an endpoint."""
    return {k - base: pairs[k][side]
            for k in range(base, min(base + LANES, len(pairs))) if active(masks, k)}


def _lines(addresses):
    return len({address // LINE_BYTES for address in addresses})


def _stage_lines(num_pairs, ks):
    return sum(_lines(WORD_BYTES * (plane * num_pairs + k) for k in ks) for plane in range(3))


def census(num_atoms, pairs, masks=None):
    check_pairs(num_atoms, pairs)
    masks = check_masks(len(pairs), masks)
    np = len(pairs)

    rounds = {'a': 0, 'b': 0}
    deepest = 0
    scatter = dict(stage=0, pairs=0, gradient_load=0, gradient_store=0)
    use_mask = np <= 1024
    replayed_tiles = 0
    for base in range(0, np, LANES):
        ks = range(base, min(base + LANES, np))
        active_ks = [k for k in ks if active(masks, k)]
        if use_mask and not active_ks:
            continue
        replayed_tiles += 1
        scatter['stage'] += _stage_lines(np, active_ks if use_mask else ks)
        scatter['pairs'] += _lines(PAIR_BYTES * k for k in active_ks)
        for side, name in enumerate('ab'):
            atoms = list(_tile_keys(pairs, masks, base, side).values())
            # The owner adds its own value first. Each loop round then
            # adds one peer, for all owners at once.
            depth = max(map(atoms.count, atoms), default=0)
            rounds[name] += max(depth - 1, 0)
            deepest = max(deepest, depth)
            lines = _lines(GRAD_BYTES * atom for atom in atoms)
            scatter['gradient_load'] += lines
            scatter['gradient_store'] += lines
    matches = 2 * replayed_tiles

    slices = pull_slices(num_atoms, pairs)
    pull = dict(slice_offsets=0, entries=0, stage=0, gradient_load=0, gradient_store=0)
    steps = nonzero_steps = additions = 0
    for index, start, columns in slices:
        owned = [index * LANES + lane for lane, entry in enumerate(columns[0]) if entry != PAD]
        lines = _lines(GRAD_BYTES * atom for atom in owned)
        pull['gradient_load'] += lines
        pull['gradient_store'] += lines
        pull['slice_offsets'] += _lines([WORD_BYTES * index, WORD_BYTES * (index + 1)])
        used = [0] * LANES
        for s, column in enumerate(columns):
            pull['entries'] += _lines(WORD_BYTES * (start + s * LANES + lane) for lane in range(LANES))
            pull['stage'] += _stage_lines(np, [e >> 1 for e in column if e != PAD and active(masks, e >> 1)])
            for lane, entry in enumerate(column):
                used[lane] += entry != PAD and active(masks, entry >> 1)
        steps += len(columns)
        nonzero_steps += max(used)
        additions += sum(used)
    return dict(
        atoms=num_atoms, pairs=np, tiles=len(masks), nonzero_pairs=sum(m.bit_count() for m in masks),
        additions=additions,
        scatter=dict(match_calls=matches, peer_rounds_a=rounds['a'], peer_rounds_b=rounds['b'],
                     peer_rounds=sum(rounds.values()), vote_calls=matches + sum(rounds.values()),
                     shuffle_calls=3 * sum(rounds.values()), deepest_match=deepest,
                     mask_shuffles=len(masks) if use_mask else 0),
        # A static table visits zero pairs too. nonzero_steps is only the
        # lower bound if the table were compacted for each evaluation.
        pull=dict(eligible=use_mask, slices=len(slices), steps=steps, nonzero_steps=nonzero_steps,
                  mask_shuffles=steps if use_mask else 0,
                  table_words=-(-num_atoms // LANES) + 1 + steps * LANES,
                  padding_words=steps * LANES - 2 * np),
        estimated_lines=dict(assumptions=ASSUMPTIONS, scatter=scatter, pull=pull,
                             scatter_total=sum(scatter.values()), pull_total=sum(pull.values())),
    )


def _fold_inputs(initial, pairs, grads, masks):
    check_pairs(len(initial), pairs)
    if len(grads) != len(pairs):
        raise ValueError('expected one gradient per pair')
    for vector in (*initial, *grads):
        if len(vector) != 3 or not all(math.isfinite(v) and f32(v) == v for v in vector):
            raise ValueError('gradients must be finite FP32 triples')
    exact = nonzero_masks(grads)
    if masks is not None and check_masks(len(pairs), masks) != exact:
        raise ValueError('nonzero masks do not match the gradients')
    return [list(vector) for vector in initial], exact


def _add(total, grad, side):
    for axis in range(3):
        total[axis] = f32(total[axis] + (-grad[axis] if side else grad[axis]))


def fold_scatter(initial, pairs, grads, masks=None):
    """Follow `ordered_add`: match, lowest-lane owner, then ascending peers."""
    out, masks = _fold_inputs(initial, pairs, grads, masks)
    for base in range(0, len(pairs), LANES):
        for side in (0, 1):
            keys = _tile_keys(pairs, masks, base, side)
            for lane, atom in keys.items():
                peers = [other for other, key in keys.items() if key == atom]
                if lane != peers[0]:
                    continue
                total = list(out[atom])
                for peer in peers:
                    _add(total, grads[base + peer], side)
                out[atom] = total
    return out


def fold_pull(initial, pairs, grads, masks=None, *, pair_order=False):
    """Follow the slice table, one owner per atom. Zero triples must be skipped:
    adding one could turn -0 into +0. `pair_order` is the negative control that
    sorts each atom's entries by pair index alone.
    """
    out, masks = _fold_inputs(initial, pairs, grads, masks)
    for index, _, columns in pull_slices(len(initial), pairs):
        for lane in range(LANES):
            row = [column[lane] for column in columns if column[lane] != PAD]
            for entry in sorted(row) if pair_order else row:
                if active(masks, entry >> 1):
                    _add(out[index * LANES + lane], grads[entry >> 1], entry & 1)
    return out
