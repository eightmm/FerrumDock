"""Generic offline virtual screening metrics with deterministic tie handling.

Computes ROC AUC, average precision (AP), enrichment factors (default 0.5%,
1%, 5%), and BEDROC (default alpha=20.0) using only the Python standard
library. Inputs fail closed on empty, mismatched, non-finite, missing, or
single-class data.

Score direction defaults to docking energy convention (lower is better,
``higher_is_better=False``). Pass ``higher_is_better=True`` for similarity or
probability scores.

Tie policies are deterministic and invariant to input order:
- ``"expected"`` (default): exact expectation over uniform random permutations
  within each equal-score tie block (closed-form, no RNG).
- ``"pessimistic"``: decoys precede actives within every tie block (lower bound).
- ``"optimistic"``: actives precede decoys within every tie block (upper bound).
"""

from collections.abc import Iterable, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass
import math
from numbers import Integral, Real

DEFAULT_EF_FRACTIONS = (0.005, 0.01, 0.05)
DEFAULT_BEDROC_ALPHA = 20.0
TIE_POLICIES = ("expected", "pessimistic", "optimistic")

__all__ = [
    "DEFAULT_BEDROC_ALPHA",
    "DEFAULT_EF_FRACTIONS",
    "TIE_POLICIES",
    "average_precision",
    "bedroc",
    "bedroc20",
    "enrichment_factor",
    "roc_auc",
    "summarize",
    "summarize_rows",
]


@dataclass(frozen=True)
class _PreparedRanking:
    n_total: int
    n_actives: int
    n_decoys: int
    higher_is_better: bool
    tie_policy: str
    # Ordered best-to-worst equal-score blocks: (block_size, block_actives)
    blocks: tuple[tuple[int, int], ...]
    tied_groups: int
    tied_items: int
    max_tie_group: int


def _as_1d_list(values, name):
    if values is None or isinstance(values, (str, bytes, bytearray, Mapping, AbstractSet)):
        raise ValueError(f"{name} must be a 1D sequence of values")
    ndim = getattr(values, "ndim", None)
    if ndim is not None and ndim != 1:
        raise ValueError(f"{name} must be 1D, got ndim={ndim}")
    if not isinstance(values, (Sequence, Iterable)):
        raise ValueError(f"{name} must be a 1D sequence of values")
    return list(values)


def _parse_finite_real(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    try:
        parsed = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds float range") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return parsed


def _parse_active_label(value, index):
    if isinstance(value, bool):
        return 1 if value else 0
    if type(value).__module__ == "numpy" and type(value).__name__ in ("bool", "bool_"):
        return 1 if bool(value) else 0
    if isinstance(value, Integral):
        integer = int(value)
        if integer in (0, 1):
            return integer
    raise ValueError(f"invalid active label at index {index}: expected bool or 0/1")


def _validate_policy(higher_is_better, tie_policy):
    if type(higher_is_better) is not bool:
        raise ValueError("higher_is_better must be a bool")
    if not isinstance(tie_policy, str) or tie_policy not in TIE_POLICIES:
        raise ValueError(f"tie_policy must be one of {TIE_POLICIES}")


def _validate_fraction(fraction):
    value = _parse_finite_real(fraction, "fraction")
    if not (0.0 < value <= 1.0):
        raise ValueError("fraction must be in (0, 1]")
    return value


def _validate_alpha(alpha):
    value = _parse_finite_real(alpha, "alpha")
    if value <= 0.0:
        raise ValueError("alpha must be positive")
    return value


def _prepare(scores, actives, *, higher_is_better=False, tie_policy="expected"):
    _validate_policy(higher_is_better, tie_policy)
    score_list = _as_1d_list(scores, "scores")
    active_list = _as_1d_list(actives, "actives")
    if not score_list:
        raise ValueError("scores and actives must be non-empty")
    if len(score_list) != len(active_list):
        raise ValueError("scores and actives must have equal length")

    pairs = []
    n_actives = 0
    for i, (raw_score, raw_active) in enumerate(zip(score_list, active_list)):
        score = _parse_finite_real(raw_score, f"score at index {i}")
        label = _parse_active_label(raw_active, i)
        n_actives += label
        # Normalize -0.0 to 0.0 and invert sign when higher is better so
        # ascending sort always orders best-to-worst.
        key = -score if higher_is_better else score
        if key == 0.0:
            key = 0.0
        pairs.append((key, label))

    n_total = len(pairs)
    n_decoys = n_total - n_actives
    if n_actives == 0 or n_decoys == 0:
        raise ValueError("requires at least one active and one decoy")

    pairs.sort(key=lambda item: item[0])

    blocks = []
    tied_groups = 0
    tied_items = 0
    max_tie_group = 1

    current_key = pairs[0][0]
    block_size = 0
    block_actives = 0
    for key, label in pairs:
        if key == current_key:
            block_size += 1
            block_actives += label
        else:
            blocks.append((block_size, block_actives))
            if block_size > 1:
                tied_groups += 1
                tied_items += block_size
                if block_size > max_tie_group:
                    max_tie_group = block_size
            current_key = key
            block_size = 1
            block_actives = label
    blocks.append((block_size, block_actives))
    if block_size > 1:
        tied_groups += 1
        tied_items += block_size
        if block_size > max_tie_group:
            max_tie_group = block_size

    return _PreparedRanking(
        n_total=n_total,
        n_actives=n_actives,
        n_decoys=n_decoys,
        higher_is_better=higher_is_better,
        tie_policy=tie_policy,
        blocks=tuple(blocks),
        tied_groups=tied_groups,
        tied_items=tied_items,
        max_tie_group=max_tie_group,
    )


def _clamp_unit(value):
    if not math.isfinite(value):
        raise ValueError("metric calculation produced a non-finite value")
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return float(value)


def _roc_auc_prepared(prepared):
    decoys_remaining = prepared.n_decoys
    terms = []
    policy = prepared.tie_policy
    for size, block_actives in prepared.blocks:
        block_decoys = size - block_actives
        decoys_after = decoys_remaining - block_decoys
        if block_actives:
            if policy == "expected":
                terms.append(block_actives * decoys_after + 0.5 * block_actives * block_decoys)
            elif policy == "pessimistic":
                terms.append(block_actives * decoys_after)
            else:
                terms.append(block_actives * decoys_remaining)
        decoys_remaining = decoys_after
    return _clamp_unit(math.fsum(terms) / (prepared.n_actives * prepared.n_decoys))


def _average_precision_prepared(prepared):
    policy = prepared.tie_policy
    seen = 0
    actives_before = 0
    terms = []
    for size, block_actives in prepared.blocks:
        if block_actives:
            if policy == "expected":
                if size == 1:
                    terms.append((actives_before + 1.0) / (seen + 1.0))
                else:
                    slope = (block_actives - 1.0) / (size - 1.0)
                    base = actives_before + 1.0
                    weight = block_actives / size
                    block_sum = math.fsum(
                        (base + (k - 1) * slope) / (seen + k) for k in range(1, size + 1)
                    )
                    terms.append(weight * block_sum)
            elif policy == "pessimistic":
                block_decoys = size - block_actives
                for j in range(1, block_actives + 1):
                    terms.append((actives_before + j) / (seen + block_decoys + j))
            else:
                for j in range(1, block_actives + 1):
                    terms.append((actives_before + j) / (seen + j))
        seen += size
        actives_before += block_actives
    return _clamp_unit(math.fsum(terms) / prepared.n_actives)


def _enrichment_factor_prepared(prepared, fraction):
    n_total = prepared.n_total
    cutoff = math.ceil(n_total * fraction)
    if cutoff < 1:
        cutoff = 1
    elif cutoff > n_total:
        cutoff = n_total

    policy = prepared.tie_policy
    seen = 0
    actives_in_top = 0.0
    for size, block_actives in prepared.blocks:
        end = seen + size
        if end <= cutoff:
            actives_in_top += block_actives
        else:
            take = cutoff - seen
            if take > 0 and block_actives > 0:
                if policy == "expected":
                    actives_in_top += take * (block_actives / size)
                elif policy == "pessimistic":
                    block_decoys = size - block_actives
                    actives_in_top += max(0, take - block_decoys)
                else:
                    actives_in_top += min(block_actives, take)
            break
        seen = end

    ef = (actives_in_top * n_total) / (cutoff * prepared.n_actives)
    if not math.isfinite(ef):
        raise ValueError("enrichment factor produced a non-finite value")
    return float(ef), cutoff


def _bedroc_prepared(prepared, alpha):
    n_total = prepared.n_total
    ra = prepared.n_actives / n_total
    one_minus_ra = prepared.n_decoys / n_total

    t_max = -math.expm1(-alpha * ra)
    denom = -math.expm1(-alpha * one_minus_ra)
    if t_max == 0.0 or denom == 0.0:
        raise ValueError("alpha is too small for finite-precision BEDROC")

    policy = prepared.tie_policy
    seen = 0
    terms = []
    for size, block_actives in prepared.blocks:
        if block_actives:
            if policy == "expected":
                terms.append(
                    (block_actives / size)
                    * math.exp(-alpha * seen / n_total)
                    * (-math.expm1(-alpha * size / n_total))
                )
            elif policy == "pessimistic":
                block_decoys = size - block_actives
                terms.append(
                    math.exp(-alpha * (seen + block_decoys) / n_total)
                    * (-math.expm1(-alpha * block_actives / n_total))
                )
            else:
                terms.append(
                    math.exp(-alpha * seen / n_total)
                    * (-math.expm1(-alpha * block_actives / n_total))
                )
        seen += size

    t_obs = math.fsum(terms)
    value = (t_obs / t_max - math.exp(-alpha * one_minus_ra)) / denom
    return _clamp_unit(value)


def _format_fraction_label(fraction):
    return f"{fraction * 100.0:g}%"


def roc_auc(scores, actives, *, higher_is_better=False, tie_policy="expected"):
    """Compute ROC AUC with deterministic tie handling."""
    prepared = _prepare(scores, actives, higher_is_better=higher_is_better, tie_policy=tie_policy)
    return _roc_auc_prepared(prepared)


def average_precision(scores, actives, *, higher_is_better=False, tie_policy="expected"):
    """Compute Average Precision (AP) with deterministic tie handling."""
    prepared = _prepare(scores, actives, higher_is_better=higher_is_better, tie_policy=tie_policy)
    return _average_precision_prepared(prepared)


def enrichment_factor(scores, actives, fraction, *, higher_is_better=False, tie_policy="expected"):
    """Compute Enrichment Factor at ``fraction`` in ``(0, 1]``."""
    validated_fraction = _validate_fraction(fraction)
    prepared = _prepare(scores, actives, higher_is_better=higher_is_better, tie_policy=tie_policy)
    ef, _ = _enrichment_factor_prepared(prepared, validated_fraction)
    return ef


def bedroc(scores, actives, alpha=DEFAULT_BEDROC_ALPHA, *, higher_is_better=False, tie_policy="expected"):
    """Compute BEDROC at exponential weight ``alpha > 0``."""
    validated_alpha = _validate_alpha(alpha)
    prepared = _prepare(scores, actives, higher_is_better=higher_is_better, tie_policy=tie_policy)
    return _bedroc_prepared(prepared, validated_alpha)


def bedroc20(scores, actives, *, higher_is_better=False, tie_policy="expected"):
    """Compute BEDROC20 (``alpha=20.0``) with deterministic tie handling."""
    return bedroc(
        scores,
        actives,
        alpha=DEFAULT_BEDROC_ALPHA,
        higher_is_better=higher_is_better,
        tie_policy=tie_policy,
    )


def summarize(
    scores,
    actives,
    *,
    higher_is_better=False,
    tie_policy="expected",
    ef_fractions=DEFAULT_EF_FRACTIONS,
    bedroc_alpha=DEFAULT_BEDROC_ALPHA,
):
    """Return a JSON-serializable summary of ROC AUC, AP, EF and BEDROC."""
    fraction_list = _as_1d_list(ef_fractions, "ef_fractions")
    if not fraction_list:
        raise ValueError("ef_fractions must be non-empty")
    validated_fractions = []
    seen_labels = set()
    for raw_fraction in fraction_list:
        fraction = _validate_fraction(raw_fraction)
        label = _format_fraction_label(fraction)
        if label in seen_labels:
            raise ValueError(f"duplicate ef_fractions entry: {label}")
        seen_labels.add(label)
        validated_fractions.append((label, fraction))

    validated_alpha = _validate_alpha(bedroc_alpha)
    prepared = _prepare(scores, actives, higher_is_better=higher_is_better, tie_policy=tie_policy)

    ef_values = {}
    ef_cutoffs = {}
    for label, fraction in validated_fractions:
        ef, cutoff = _enrichment_factor_prepared(prepared, fraction)
        ef_values[label] = ef
        ef_cutoffs[label] = cutoff

    return {
        "n_total": prepared.n_total,
        "n_actives": prepared.n_actives,
        "n_decoys": prepared.n_decoys,
        "active_fraction": prepared.n_actives / prepared.n_total,
        "higher_is_better": prepared.higher_is_better,
        "tie_policy": prepared.tie_policy,
        "ties": {
            "has_ties": prepared.tied_groups > 0,
            "tied_groups": prepared.tied_groups,
            "tied_items": prepared.tied_items,
            "max_tie_group": prepared.max_tie_group,
        },
        "roc_auc": _roc_auc_prepared(prepared),
        "average_precision": _average_precision_prepared(prepared),
        "ef": ef_values,
        "ef_cutoffs": ef_cutoffs,
        "bedroc_alpha": validated_alpha,
        "bedroc": _bedroc_prepared(prepared, validated_alpha),
    }


def summarize_rows(
    rows,
    *,
    id_key="id",
    score_key="score",
    active_key="active",
    higher_is_better=False,
    tie_policy="expected",
    ef_fractions=DEFAULT_EF_FRACTIONS,
    bedroc_alpha=DEFAULT_BEDROC_ALPHA,
):
    """Validate structured screening rows (unique IDs, no missing scores) and summarize."""
    row_list = _as_1d_list(rows, "rows")
    if not row_list:
        raise ValueError("rows must be non-empty")
    for key_name, key in (("id_key", id_key), ("score_key", score_key), ("active_key", active_key)):
        if not isinstance(key, str) or not key:
            raise ValueError(f"{key_name} must be a non-empty string")

    seen_ids = set()
    scores = []
    actives = []
    for i, row in enumerate(row_list):
        if not isinstance(row, Mapping):
            raise ValueError(f"row {i} must be a mapping")
        for key in (id_key, score_key, active_key):
            if key not in row:
                raise ValueError(f"row {i} missing required key {key!r}")
        compound_id = row[id_key]
        if not isinstance(compound_id, str) or not compound_id or compound_id.strip() != compound_id:
            raise ValueError(f"invalid id at row {i}")
        if compound_id in seen_ids:
            raise ValueError(f"duplicate id {compound_id!r}")
        seen_ids.add(compound_id)
        scores.append(row[score_key])
        actives.append(row[active_key])

    return summarize(
        scores,
        actives,
        higher_is_better=higher_is_better,
        tie_policy=tie_policy,
        ef_fractions=ef_fractions,
        bedroc_alpha=bedroc_alpha,
    )
