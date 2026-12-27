"""Standalone descriptive statistics for Vina scores and experimental logKa.

Call summarize(rows, draws=10000, seed=20261226) with one row per complex.
The result is JSON-compatible. Each metric has a value and a reason (null
when defined). Bootstrap entries give percentile bounds, valid draw counts
and reasons for unavailable intervals. All errors are in log10 units.
"""

import math
from collections import defaultdict
from numbers import Real

import numpy as np
from scipy.stats import kendalltau, spearmanr


RT_LN10 = 0.00198720425864083 * 298.15 * math.log(10)  # kcal/mol


def _validate(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a nonempty list")
    groups = defaultdict(list)
    codes = set()
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or row.keys() != {"code", "target", "logKa", "score"}:
            raise ValueError(f"row {i} requires code, target, logKa and score")
        code, target = row["code"], row["target"]
        if not isinstance(code, str) or not code or code.strip() != code:
            raise ValueError(f"invalid code at row {i}")
        if code.casefold() in codes:
            raise ValueError(f"duplicate code {code!r}")
        codes.add(code.casefold())
        if type(target) is not int:
            raise ValueError(f"invalid target at row {i}")
        for key in ("logKa", "score"):
            value = row[key]
            if key == "score" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"invalid {key} at row {i}")
            try:
                finite = math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError(f"nonfinite {key} at row {i}")
        groups[target].append(row)
    return {target: sorted(groups[target], key=lambda row: row["code"])
            for target in sorted(groups)}


def _metric(value=None, reason=None):
    if value is None:
        return {"value": None, "reason": reason}
    if not math.isfinite(value):
        raise ValueError("affinity values exceed numerical range")
    return {"value": float(value), "reason": None}


def _center(values, present, count):
    # Subtract a sample value first so constant samples stay exactly zero,
    # even when the mean of repeated floating-point values would round.
    first = np.argmax(present, axis=-1, keepdims=True)
    shifted = np.where(present, values - np.take_along_axis(values, first, axis=-1), 0)
    mean = shifted.sum(axis=-1, keepdims=True) / np.maximum(count, 1)
    return np.where(present, shifted - mean, 0)


def _pearson(x, y):
    """Compute along the last axis, ignoring missing pairs."""
    present = np.isfinite(x)
    count = present.sum(axis=-1, keepdims=True)
    x = _center(x, present, count)
    y = _center(y, present, count)
    norm = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    return np.divide((x * y).sum(axis=-1), norm, out=np.full_like(norm, np.nan),
                     where=norm > 0).clip(-1, 1)


def _correlations(x, y):
    reason = None
    if len(x) < 2:
        reason = "fewer than two scored complexes"
    elif np.ptp(x) == 0 or np.ptp(y) == 0:
        reason = "constant score or logKa"
    if reason:
        return {key: _metric(reason=reason) for key in ("pearson", "spearman", "kendall_tau_b")}
    return {
        "pearson": _metric(_pearson(x, y)),
        "spearman": _metric(spearmanr(x, y)[0]),
        "kendall_tau_b": _metric(kendalltau(x, y, variant="b")[0]),
    }


def _global(x, y, energy):
    metrics = _correlations(x, y)
    n = len(x)
    if n and energy:
        error = x / RT_LN10 - y
        metrics.update(bias=_metric(error.mean()), mae=_metric(np.abs(error).mean()),
                       rmse=_metric(np.sqrt(np.mean(error ** 2))))
    else:
        for key in ("bias", "mae", "rmse"):
            metrics[key] = _metric(reason="no scored complexes" if energy else "not an energy score")

    # Descriptive regression of logKa on -score with an intercept.
    # The residuals are used solely to describe scatter in this sample.
    reason = None
    if n < 2:
        reason = "fewer than two scored complexes"
    elif np.ptp(x) == 0:
        reason = "constant score"
    else:
        centered = _center(x, np.isfinite(x), n)
        response = _center(y, np.isfinite(y), n)
        residual = response - centered * (centered @ response / (centered @ centered))
        sse = residual @ residual
    for df in (1, 2):
        key = f"ols_residual_sd_n_minus_{df}"
        if reason or n <= df:
            metrics[key] = _metric(reason=reason or "no residual degrees of freedom")
        else:
            metrics[key] = _metric(math.sqrt(sse / (n - df)))
    return metrics


def _target(target, rows, x, y):
    result = {"target": target, "total": len(rows), "scored": len(x), "reason": None}
    if len(rows) != 5 or len(x) != 5:
        result["reason"] = "requires exactly five complexes with scores"
        return result
    correlations = _correlations(x, y)
    for key in ("spearman", "kendall_tau_b"):
        result[key] = correlations[key]
    for label, extreme in (("strong", np.max), ("weak", np.min)):
        observed = y == extreme(y)
        predicted = x == extreme(x)
        if observed.sum() != 1:
            strict = inclusive = _metric(reason="tied experimental extreme")
        else:
            hit = bool(np.any(observed & predicted))
            strict = _metric(hit and predicted.sum() == 1)
            inclusive = _metric(hit)
        result[f"top_{label}_strict"] = strict
        result[f"top_{label}_inclusive"] = inclusive
    return result


def _interval(values, clusters):
    valid = values[np.isfinite(values)]
    result = {"low": None, "high": None, "valid_draws": len(valid), "reason": None}
    if clusters < 2:
        result["reason"] = "fewer than two contributing targets"
    elif not len(valid):
        result["reason"] = "no defined bootstrap draws"
    else:
        result["low"], result["high"] = np.percentile(valid, [2.5, 97.5]).tolist()
    return result


def _bootstrap(pairs, target_values, draws, seed, energy):
    # Pad unequal clusters with NaN. Sample all targets, including missing
    # ones, and pool the scored complexes with their sampled multiplicities.
    count = len(pairs)
    width = max(1, max(len(x) for x, _ in pairs))
    data = np.full((count, 2, width), np.nan)
    for i, (x, y) in enumerate(pairs):
        data[i, :, :len(x)] = x, y
    rng = np.random.default_rng(seed)
    samples = {key: np.full(draws, np.nan) for key in ("pearson", *target_values)}
    if energy:
        samples["rmse"] = np.full(draws, np.nan)
    batch = max(1, 250000 // (count * width))
    for start in range(0, draws, batch):
        block = slice(start, min(start + batch, draws))
        indices = rng.integers(count, size=(block.stop - start, count))
        selected = data[indices]
        x = selected[:, :, 0].reshape(len(indices), -1)
        y = selected[:, :, 1].reshape(len(indices), -1)
        samples["pearson"][block] = _pearson(x, y)
        n = np.isfinite(x).sum(axis=1)
        with np.errstate(invalid="ignore"):
            if energy:
                samples["rmse"][block] = np.sqrt(np.nansum((x / RT_LN10 - y) ** 2, axis=1) / n)
            for key, values in target_values.items():
                selected_values = values[indices]
                defined = np.isfinite(selected_values).sum(axis=1)
                samples[key][block] = np.nansum(selected_values, axis=1) / defined
    scored = sum(bool(len(x)) for x, _ in pairs)
    return {key: _interval(values, np.isfinite(target_values[key]).sum() if key in target_values else scored)
            for key, values in samples.items()}


def paired_pearson(left, right, draws=10000, seed=20261226):
    """Right minus left on common IDs. Resample the same target indices for both arms."""
    if type(draws) is not int or draws < 1 or type(seed) is not int or seed < 0:
        raise ValueError('invalid bootstrap parameters')
    a, b = _validate(left), _validate(right)
    if a.keys() != b.keys():
        raise ValueError('target drift')
    data = np.full((len(a), 3, max(map(len, a.values()))), np.nan)
    for i, key in enumerate(a):
        for j, (u, v) in enumerate(zip(a[key], b[key], strict=True)):
            if u['code'] != v['code'] or u['logKa'] != v['logKa']:
                raise ValueError('paired identity drift')
            if u['score'] is not None and v['score'] is not None:
                data[i, :, j] = -u['score'], -v['score'], u['logKa']
    present = np.isfinite(data[:, 0])
    n = int(present.sum())
    clusters = int(present.any(axis=1).sum())
    def delta(sample):
        x, z, y = [sample[:, :, i].reshape(len(sample), -1) for i in range(3)]
        return _pearson(z, y) - _pearson(x, y)
    point = delta(data[None])[0]
    rng = np.random.default_rng(seed)
    samples = np.full(draws, np.nan)
    batch = max(1, 250000 // present.size)
    for start in range(0, draws, batch):
        count = min(batch, draws - start)
        ids = rng.integers(len(data), size=(count, len(data)))
        samples[start:start+count] = delta(data[ids])
    return dict(total=len(left), matched=n, targets=clusters, draws=draws, seed=seed,
                delta=_metric(point) if math.isfinite(point) else _metric(reason='undefined paired correlation'),
                interval=_interval(samples, clusters))


@np.errstate(over="raise", divide="raise", invalid="raise")
def summarize(rows, draws=10000, seed=20261226, *, energy=True):
    """Return coverage, global metrics, per-target rankings and 95% cluster CIs.

    For dimensionless ranking keys set energy=False to disable raw pK conversion.
    Global correlations use -score and logKa on scored rows. Bias is the
    mean of (-score / RT_LN10) - logKa. Coverage counts all input rows.
    Only complete five-complex targets enter ranking means. Tied experimental
    extremes are undefined for that endpoint. Strict hits require a unique
    predicted extreme. Inclusive hits allow any prediction tie containing it.
    Undefined metrics are excluded from means and counted separately.
    Bootstrap intervals cover global Pearson and RMSE and each target mean.
    A draw samples as many targets as supplied, with replacement. Intervals
    require at least two contributing targets and report valid draw counts.
    """
    if type(draws) is not int or draws < 1 or type(seed) is not int or seed < 0:
        raise ValueError("draws must be a positive integer and seed a nonnegative integer")
    groups = _validate(rows)
    pairs, targets = [], []
    for target, group in groups.items():
        scored = [row for row in group if row["score"] is not None]
        x = -np.array([row["score"] for row in scored], dtype=float)
        y = np.array([row["logKa"] for row in scored], dtype=float)
        pairs.append((x, y))
        targets.append(_target(target, group, x, y))
    x, y = (np.concatenate(values) for values in zip(*pairs))
    keys = ["spearman", "kendall_tau_b", "top_strong_strict", "top_strong_inclusive",
            "top_weak_strict", "top_weak_inclusive"]
    values = {key: np.array([target.get(key, {}).get("value") for target in targets], dtype=float)
              for key in keys}
    means = {}
    for key, column in values.items():
        valid = column[np.isfinite(column)]
        metric = _metric(valid.mean()) if len(valid) else _metric(reason="no defined complete targets")
        means[key] = dict(metric, defined_targets=len(valid))
    return {
        "coverage": {"total": len(rows), "scored": len(x), "missing": len(rows) - len(x),
                     "targets": len(targets), "complete_five": sum(t["reason"] is None for t in targets),
                     "missing_codes": [row["code"] for group in groups.values()
                                       for row in group if row["score"] is None]},
        "rt_ln10_kcal_mol": RT_LN10 if energy else None,
        "global": _global(x, y, energy),
        "per_target": targets,
        "target_means": means,
        "bootstrap": {"draws": draws, "seed": seed, "confidence": 0.95,
                      "intervals": _bootstrap(pairs, values, draws, seed, energy)},
    }
