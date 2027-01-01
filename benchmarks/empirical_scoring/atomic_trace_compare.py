"""Parse and compare raw CR07 per-evaluation CUDA trace buffers.

Validates the fixed-size u32 wire buffer defined by ``atomic_trace_device.py``
(32 chain stripes x (2160 + 1) rows x 8 little-endian u32 words) and reports
per-chain first differences without inferring temporal order across GPU chains.

Phase status masks emitted by ``eval_chart_pose_bounded``:
  1  (ENTERED):                         rejected before digest and total
  3  (ENTERED | DIGEST):                unstaged digest written, no total
  5  (ENTERED | TOTAL):                 staged total written, no digest (e.g. Armijo reject)
  7  (ENTERED | DIGEST | TOTAL):        digest and total written, rejected before return
  15 (ENTERED | DIGEST | TOTAL | COMPLETE): completed evaluation

Words whose phase bit is clear must keep host ``FILL`` (0xffffffff). Populated
words (including ``solve``, ``upper_bits``, digests when ``DIGEST`` is set, and
``total_bits`` when ``TOTAL`` is set) may naturally hold ``0xffffffff``.
"""

from array import array
import sys

if __package__:
    from .atomic_trace_device import (
        CHAINS, FILL, FLAGS, MAGIC, MUTATE_TAG, ROWS, STATUS, STRIDE, TOTAL_WORDS, WORDS,
    )
else:
    from atomic_trace_device import (
        CHAINS, FILL, FLAGS, MAGIC, MUTATE_TAG, ROWS, STATUS, STRIDE, TOTAL_WORDS, WORDS,
    )

TOTAL_BYTES = TOTAL_WORDS * 4
ENTERED, DIGEST, TOTAL, COMPLETE = (
    STATUS['ENTERED'], STATUS['DIGEST'], STATUS['TOTAL'], STATUS['COMPLETE'],
)
VALID_STATUS = frozenset((ENTERED, ENTERED | DIGEST, ENTERED | TOTAL,
                          ENTERED | DIGEST | TOTAL, ENTERED | DIGEST | TOTAL | COMPLETE))
OVERFLOW, MUTATED, UNTRACED_LBFGS, FINISHED = (
    FLAGS['OVERFLOW'], FLAGS['MUTATED'], FLAGS['UNTRACED_LBFGS'], FLAGS['FINISHED'],
)
ALL_FLAGS = OVERFLOW | MUTATED | UNTRACED_LBFGS | FINISHED

HEADER_FIELDS = ('count', 'solve', 'flags', 'mutate')
ROW_FIELDS = ('solve', 'upper_bits', 'status', 'coords_digest', 'grad_digest', 'total_bits')
CAUSAL_FIELDS = ('solve', 'upper_bits', 'coords_digest', 'grad_digest', 'total_bits')


def _check_fill_words(raw, start_word, end_word, label):
    """Verify every u32 word in [start_word, end_word) equals host FILL."""
    count = end_word - start_word
    if count <= 0 or raw[start_word * 4 : end_word * 4] == b'\xff' * (count * 4):
        return
    for offset in range(count):
        pos = (start_word + offset) * 4
        if raw[pos : pos + 4].tobytes() != b'\xff\xff\xff\xff':
            raise ValueError(f'{label}: non-fill word at offset {offset}')


def _parse_expected(expected_counts):
    if isinstance(expected_counts, (str, bytes, bytearray, memoryview)):
        raise ValueError('expected_counts must be a sequence of per-chain ints')
    counts = tuple(expected_counts)
    if len(counts) > CHAINS:
        raise ValueError(f'expected_counts length {len(counts)} exceeds {CHAINS} chains')
    for chain, count in enumerate(counts):
        if type(count) is not int or not 0 <= count <= ROWS:
            raise ValueError(f'chain {chain}: invalid expected count {count!r}')
    return counts


def _unpack_words(data):
    raw = memoryview(data).cast('B')
    if len(raw) != TOTAL_BYTES:
        raise ValueError(f'trace buffer is {len(raw)} bytes, expected {TOTAL_BYTES}')
    words = array('I')
    if words.itemsize != 4:
        raise RuntimeError(f'unsupported array("I") itemsize {words.itemsize}')
    words.frombytes(raw)
    if sys.byteorder != 'little':
        words.byteswap()
    return raw, words


def _parse_chain(raw, words, chain, expected, allow_mutation):
    base = chain * STRIDE
    count, solve, flags, magic, mutate, u5, u6, u7 = words[base : base + WORDS]
    if magic != MAGIC:
        raise ValueError(f'chain {chain}: bad magic {magic:#010x}, expected {MAGIC:#010x}')
    if u5 != FILL or u6 != FILL or u7 != FILL:
        raise ValueError(f'chain {chain}: non-fill unused header tail')
    if flags & ~ALL_FLAGS:
        raise ValueError(f'chain {chain}: unknown flag bits {flags:#x}')
    if flags & UNTRACED_LBFGS:
        raise ValueError(f'chain {chain}: UNTRACED_LBFGS set')
    if flags & OVERFLOW:
        raise ValueError(f'chain {chain}: OVERFLOW set (count={count})')
    if not (flags & FINISHED):
        raise ValueError(f'chain {chain}: FINISHED flag missing')
    if count > ROWS:
        raise ValueError(f'chain {chain}: count {count} exceeds ROWS ({ROWS})')
    if count != expected:
        raise ValueError(f'chain {chain}: count {count} != expected {expected}')

    mutated = bool(flags & MUTATED)
    mutate_row = None
    if not allow_mutation:
        if mutated or mutate != FILL:
            raise ValueError(f'chain {chain}: unexpected mutation state (flags={flags:#x}, mutate={mutate:#010x})')
    elif mutate == FILL:
        if mutated:
            raise ValueError(f'chain {chain}: MUTATED set without armed mutate word')
    else:
        if (mutate & 0xffff0000) != MUTATE_TAG:
            raise ValueError(f'chain {chain}: bad mutate tag {mutate:#010x}')
        mutate_row = mutate & 0xffff
        if mutate_row >= ROWS:
            raise ValueError(f'chain {chain}: mutate target {mutate_row} exceeds ROWS ({ROWS})')

    rows = []
    previous_solve = 0
    for idx in range(count):
        off = base + (idx + 1) * WORDS
        status, row_solve, c_lo, c_hi, g_lo, g_hi, total_bits, upper_bits = words[off : off + WORDS]
        if status not in VALID_STATUS:
            raise ValueError(f'chain {chain} row {idx}: invalid status mask {status:#x}')
        if row_solve == FILL or row_solve < previous_solve:
            raise ValueError(f'chain {chain} row {idx}: unwritten or out-of-order solve id')
        previous_solve = row_solve
        if status & DIGEST:
            coords_digest = c_lo | (c_hi << 32)
            grad_digest = g_lo | (g_hi << 32)
        else:
            if c_lo != FILL or c_hi != FILL or g_lo != FILL or g_hi != FILL:
                raise ValueError(f'chain {chain} row {idx}: non-fill digest words with DIGEST clear')
            coords_digest = None
            grad_digest = None
        if status & TOTAL:
            row_total = total_bits
        else:
            if total_bits != FILL:
                raise ValueError(f'chain {chain} row {idx}: non-fill total word with TOTAL clear')
            row_total = None
        rows.append(dict(
            status=status, solve=row_solve, coords_digest=coords_digest,
            grad_digest=grad_digest, total_bits=row_total, upper_bits=upper_bits,
        ))

    if rows and (solve == FILL or solve < previous_solve):
        raise ValueError(f'chain {chain}: header solve id precedes the last evaluation')
    if mutate_row is not None:
        reached = mutate_row < count and bool(rows[mutate_row]['status'] & DIGEST)
        if mutated != reached:
            raise ValueError(f'chain {chain}: MUTATED={mutated} inconsistent with target row {mutate_row}')

    _check_fill_words(raw, base + (count + 1) * WORDS, base + STRIDE, f'chain {chain} unused rows')
    return dict(chain=chain, count=count, solve=solve, flags=flags, mutate=mutate, rows=tuple(rows))


def parse(data, expected_counts, allow_mutation=False):
    """Validate and decode a raw CR07 trace buffer into per-chain dicts."""
    if type(allow_mutation) is not bool:
        raise ValueError('allow_mutation must be a bool')
    counts = _parse_expected(expected_counts)
    raw, words = _unpack_words(data)
    chains = tuple(_parse_chain(raw, words, c, exp, allow_mutation) for c, exp in enumerate(counts))
    _check_fill_words(raw, len(counts) * STRIDE, TOTAL_WORDS, 'unused chain stripes')
    return chains


def _row_reason(ra, rb):
    for field in CAUSAL_FIELDS:
        va, vb = ra[field], rb[field]
        if va is not None and vb is not None and va != vb:
            return field
    return 'status'


def first_differences(a, b):
    """Return explicit chain-count, header, length, and per-chain first row diffs.

    Each chain is compared independently; no temporal order across chains is
    inferred. Returns ``{'chain_count': ..., 'chains': {...}}``.
    """
    chain_count = None if len(a) == len(b) else (len(a), len(b))
    chains = {}
    for idx, (ca, cb) in enumerate(zip(a, b)):
        header = {k: (ca[k], cb[k]) for k in HEADER_FIELDS if ca[k] != cb[k]}
        ra_list, rb_list = ca['rows'], cb['rows']
        length = None if len(ra_list) == len(rb_list) else (len(ra_list), len(rb_list))
        row_idx = None
        reason = None
        fields = {}
        for r, (ra, rb) in enumerate(zip(ra_list, rb_list)):
            diff = {k: (ra[k], rb[k]) for k in ROW_FIELDS if ra[k] != rb[k]}
            if diff:
                row_idx = r
                reason = _row_reason(ra, rb)
                fields = diff
                break
        if row_idx is None and length is not None:
            row_idx = min(len(ra_list), len(rb_list))
            reason = 'length'
        elif row_idx is None and header:
            reason = 'header'
        if header or length is not None or row_idx is not None:
            chains[idx] = dict(header=header, length=length, row=row_idx, reason=reason, fields=fields)
    return dict(chain_count=chain_count, chains=chains)
