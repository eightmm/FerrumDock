"""Expanded benchmark comparator protocol (P2 #27): analysis of recorded runs.

Standard library only. This module never runs an engine; it validates and
summarizes runs that other tools recorded (``compare_engines.py`` reports or
the FD-008 upstream comparison manifest) so that two engines are compared on
identical inputs, seeds and scoring profile, with every exclusion counted.

Reported quantities
* Matched-quality runtime ratio: for each (case, seed) unit where BOTH engines
  reach the RMSD threshold, ``baseline_time / candidate_time`` (mean over
  repeats); the summary is the geometric mean. Units where only one engine
  succeeds are counted, not dropped silently, because ignoring them biases the
  ratio toward the engine that fails more.
* Fixed-time success rate: fraction of ALL (case, seed) units whose run
  completed within the time budget AND reached the RMSD threshold; failed and
  timed-out runs count as failures.
* Symmetry-vs-raw delta: ``raw - symmetric`` top-1 RMSD per engine, and how
  many units flip across the threshold. A symmetric value is only as exact as
  the symmetry enumeration; inexact enumeration is counted.
* Seed variance: sample (n-1) standard deviation across seeds per engine and
  case; reported as ``null`` with a reason when fewer than 2 seeds exist.

Strict validation rejects the whole input, listing every problem, when engines
do not share the same (case, seed, repeat) units, input digests or scoring
profile, when a run is duplicated or copied under another seed, when a declared
run count disagrees with the rows, or when values are not finite and positive.
"""
import argparse
import json
import math
import os
import statistics
import sys
import tempfile
from pathlib import Path

SCHEMA = "fd-pareto-protocol-v1"
RMSD_KINDS = ("top1_raw", "top1_sym", "best_raw", "best_sym")
MAX_SEED = 2147483647
SYM_TOLERANCE = 1e-9


class ProtocolError(ValueError):
    """Raised with every validation problem found, one per line."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("\n".join(self.problems))


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _finite_positive(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0)


def _finite_nonneg(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0)


def _valid_digests(value):
    return (isinstance(value, dict) and len(value) > 0
            and all(isinstance(k, str) and k and isinstance(v, str) and v
                    for k, v in value.items()))


class Config:
    def __init__(self, baseline, candidate, success_rmsd=2.0, rmsd_kind="top1_raw",
                 quality_thresholds=None, time_budgets_s=(1.0, 2.0, 5.0, 10.0, 30.0, 60.0),
                 expected_profile=None, require_input_digests=True,
                 exclude_inexact_symmetry=False, min_units=1):
        self.baseline = baseline
        self.candidate = candidate
        self.success_rmsd = success_rmsd
        self.rmsd_kind = rmsd_kind
        self.quality_thresholds = tuple(quality_thresholds or (success_rmsd,))
        self.time_budgets_s = tuple(time_budgets_s)
        self.expected_profile = expected_profile
        self.require_input_digests = require_input_digests
        self.exclude_inexact_symmetry = exclude_inexact_symmetry
        self.min_units = min_units
        problems = []
        if not baseline or not candidate or baseline == candidate:
            problems.append("baseline and candidate must be two different engine names")
        if rmsd_kind not in RMSD_KINDS:
            problems.append(f"rmsd_kind must be one of {RMSD_KINDS}")
        if not _finite_positive(success_rmsd):
            problems.append("success_rmsd must be finite and positive")
        if not all(_finite_positive(v) for v in self.quality_thresholds) or not self.quality_thresholds:
            problems.append("quality_thresholds must be finite and positive")
        if not self.time_budgets_s or not all(_finite_positive(v) for v in self.time_budgets_s):
            problems.append("time_budgets_s must be finite and positive")
        if not _is_int(min_units) or min_units < 1:
            problems.append("min_units must be a positive integer")
        if problems:
            raise ProtocolError(problems)


# ------------------------------------------------------------------ adapters

def run_record(engine, case, seed, repeat, profile, status, wall_s, raw=None, sym=None,
               best_raw=None, best_sym=None, sym_exact=None, evaluations=None,
               input_digests=None, output_sha256=None, timing_source=None):
    """Normalize one run while retaining the source's evaluation scope.

    The latency adapter counts search evaluations. FD-008 reports its
    all-stage total. Do not use this field to match work across adapters.
    """
    return {"engine": engine, "case": case, "seed": seed, "repeat": repeat,
            "profile": profile, "status": status, "wall_s": wall_s,
            "top1_raw": raw, "top1_sym": sym, "best_raw": best_raw, "best_sym": best_sym,
            "sym_exact": sym_exact, "evaluations": evaluations,
            "input_digests": input_digests, "output_sha256": output_sha256,
            "timing_source": timing_source}


def _argv_value(argv, flag):
    if isinstance(argv, list) and flag in argv:
        i = argv.index(flag)
        if i + 1 < len(argv):
            return argv[i + 1]
    return None


def runs_from_latency_report(report):
    """Rows of a ``fd-engine-latency-v1`` report written by compare_engines.py.

    Wall time is the engine process time (``process_wall_seconds``), not the
    time including validation. A failed run keeps its elapsed time and counts
    as a failure; it is never dropped.
    """
    if report.get("schema") != "fd-engine-latency-v1":
        raise ProtocolError(["not an fd-engine-latency-v1 report"])
    out = []
    for row in report.get("runs", []):
        metrics = row.get("metrics") or {}
        effort = row.get("effort")
        if effort is not None and not isinstance(effort, dict):
            raise ProtocolError(["latency run effort must be an object or null"])
        evaluations = (effort or {}).get("total_evaluations")
        if evaluations is not None and (not _is_int(evaluations) or evaluations < 0):
            raise ProtocolError(["invalid latency run total_evaluations"])
        done = row.get("status") == "completed"
        if done:
            wall = row.get("process_wall_seconds")
            timing_source = "process_wall_seconds"
        elif "wall_seconds_including_validation" in row:
            wall = row.get("wall_seconds_including_validation")
            timing_source = "wall_seconds_including_validation"
        else:
            wall = row.get("process_wall_seconds")
            timing_source = "process_wall_seconds"
        out.append(run_record(
            row.get("engine"), row.get("case"), row.get("seed"), row.get("repeat", 0),
            _argv_value(row.get("argv"), "--scoring"), row.get("status"), wall,
            metrics.get("top1_direct"), metrics.get("top1_graph_diagnostic"),
            metrics.get("best_direct"), metrics.get("best_graph_diagnostic"),
            metrics.get("graph_enumeration_complete"), evaluations,
            (report.get("cases") or {}).get(row.get("case")), row.get("output_sha256"),
            timing_source=timing_source))
    return out


def runs_from_fd008(doc, profile):
    """Rows of an ``fd008-upstream-comparison-v1`` manifest for ONE profile.

    The manifest mixes profiles, so the caller names the one to analyze. It
    carries no input digests; analyze it with ``require_input_digests=False``.
    """
    if doc.get("schema") != "fd008-upstream-comparison-v1":
        raise ProtocolError(["not an fd008-upstream-comparison-v1 manifest"])
    out = []
    for row in doc.get("runs", []):
        if row.get("profile") != profile:
            continue
        total_ms, timing_source = None, None
        for field in ("total_ms", "manifest_total_ms", "subprocess_wall_ms"):
            if row.get(field) is not None:
                total_ms = row[field]
                timing_source = field
                break
        status = row.get("status", "completed")
        sym_exact = row["sym_exact"] if "sym_exact" in row else True
        out.append(run_record(
            row.get("tool"), row.get("complex"), row.get("seed"), 0, row.get("profile"),
            status, None if total_ms is None else total_ms / 1000.0,
            row.get("top1_raw_rmsd_a"), row.get("top1_sym_rmsd_a"),
            row.get("best_raw_rmsd_a"), row.get("best_sym_rmsd_a"), sym_exact,
            row.get("total_evaluations"), None, None, timing_source=timing_source))
    return out


def declared_from_doc(doc, fd008_profile=None):
    """Return ``(declared_runs, expected_units)`` from metadata, never row counts."""
    schema = doc.get("schema")
    if schema == "fd-engine-latency-v1":
        expected_units = None
        settings = doc.get("settings")
        if isinstance(settings, dict):
            cases = settings.get("cases")
            seeds = settings.get("seeds")
            repeats = settings.get("repeats", 1)
            if isinstance(cases, list) and isinstance(seeds, list):
                if not _is_int(repeats) or repeats < 1:
                    raise ProtocolError(["settings.repeats must be a positive integer"])
                expected_units = {
                    (c, s, r) for c in cases for s in seeds for r in range(repeats)
                }
        declared = doc.get("declared_runs")
        if declared is not None:
            if not _is_int(declared) or declared < 0:
                raise ProtocolError(["declared_runs must be a non-negative integer"])
        elif expected_units is not None and isinstance(doc.get("engines"), dict) and doc["engines"]:
            declared = len(doc["engines"]) * len(expected_units)
        return declared, expected_units
    if schema == "fd008-upstream-comparison-v1":
        declared = doc.get("declared_runs")
        if declared is None and isinstance(doc.get("declared_runs_by_profile"), dict):
            declared = doc["declared_runs_by_profile"].get(fd008_profile)
        if declared is not None and (not _is_int(declared) or declared < 0):
            raise ProtocolError(["declared_runs must be a non-negative integer"])
        return declared, None
    return None, None


# ---------------------------------------------------------------- validation

def validate(runs, config, declared_runs=None, expected_units=None):
    """Raise ProtocolError listing every problem; return the runs otherwise."""
    problems = []
    if declared_runs is not None and declared_runs != len(runs):
        problems.append(f"declared {declared_runs} runs but {len(runs)} rows present")
    seen = {}
    for i, r in enumerate(runs):
        tag = f"row {i} ({r.get('engine')}/{r.get('case')}/{r.get('seed')})"
        for key in ("engine", "case"):
            if not isinstance(r.get(key), str) or not r[key]:
                problems.append(f"{tag}: {key} must be a non-empty string")
        if not _is_int(r.get("seed")) or not 1 <= r["seed"] <= MAX_SEED:
            problems.append(f"{tag}: seed must be an integer in 1..{MAX_SEED}")
        if not _is_int(r.get("repeat")) or r["repeat"] < 0:
            problems.append(f"{tag}: repeat must be a non-negative integer")
        if r.get("status") not in ("completed", "failed"):
            problems.append(f"{tag}: status must be 'completed' or 'failed'")
        if not _finite_positive(r.get("wall_s")):
            problems.append(f"{tag}: wall time must be finite and positive")
        values = [r.get(k) for k in ("top1_raw", "top1_sym", "best_raw", "best_sym")]
        for k, v in zip(("top1_raw", "top1_sym", "best_raw", "best_sym"), values):
            if v is not None and not _finite_nonneg(v):
                problems.append(f"{tag}: {k} must be finite and non-negative")
        if r.get("status") == "completed" and r.get(config.rmsd_kind) is None:
            problems.append(f"{tag}: completed run lacks {config.rmsd_kind}")
        if (_finite_nonneg(r.get("top1_raw")) and _finite_nonneg(r.get("top1_sym"))
                and r["top1_sym"] > r["top1_raw"] + SYM_TOLERANCE):
            problems.append(f"{tag}: symmetric RMSD exceeds raw RMSD (not the same pose or metric)")
        if r.get("evaluations") is not None and (not _is_int(r["evaluations"]) or r["evaluations"] < 0):
            problems.append(f"{tag}: evaluations must be a non-negative integer")
        key = (r.get("engine"), r.get("case"), r.get("seed"), r.get("repeat"))
        if key in seen:
            problems.append(f"{tag}: duplicate run for engine/case/seed/repeat (rows {seen[key]} and {i})")
        seen.setdefault(key, i)
    # The same measurement under different seeds or repeats is an inflated count.
    fingerprints = {}
    for i, r in enumerate(runs):
        fp = (r.get("engine"), r.get("wall_s"), r.get("top1_raw"), r.get("top1_sym"),
              r.get("best_raw"), r.get("output_sha256"))
        other = fingerprints.setdefault(fp, i)
        if other != i and (runs[other].get("seed"), runs[other].get("case"), runs[other].get("repeat")) != \
                (r.get("seed"), r.get("case"), r.get("repeat")):
            problems.append(
                f"rows {other} and {i}: identical timing and quality under different "
                "case/seed/repeat; a measurement was duplicated")
    profiles = {r.get("profile") for r in runs}
    if None in profiles:
        problems.append("every run must name its scoring profile")
    if len(profiles - {None}) > 1:
        problems.append(f"mixed scoring profiles: {sorted(profiles - {None})}")
    if config.expected_profile and profiles - {config.expected_profile}:
        problems.append(f"runs use profile(s) {sorted(p for p in profiles if p != config.expected_profile)} "
                        f"but {config.expected_profile!r} is required")
    engines = {r.get("engine") for r in runs}
    for name in (config.baseline, config.candidate):
        if name not in engines:
            problems.append(f"engine {name!r} has no runs")
    units = {}
    for r in runs:
        units.setdefault(r.get("engine"), set()).add((r.get("case"), r.get("seed"), r.get("repeat")))
    reference = units.get(config.baseline)
    for name in (config.candidate,):
        if reference is not None and name in units and units[name] != reference:
            missing = sorted(reference - units[name], key=repr)
            extra = sorted(units[name] - reference, key=repr)
            problems.append(f"{name!r} and {config.baseline!r} differ in case/seed/repeat units "
                            f"(missing {missing[:3]}, extra {extra[:3]})")
    if expected_units is not None:
        for name in (config.baseline, config.candidate):
            if name in units and units[name] != expected_units:
                missing = sorted(expected_units - units[name], key=repr)
                extra = sorted(units[name] - expected_units, key=repr)
                problems.append(
                    f"{name!r} does not cover declared settings units "
                    f"(missing {missing[:3]}, extra {extra[:3]})")
    if reference is not None and len({(c, s) for c, s, _ in reference}) < config.min_units:
        problems.append(f"fewer than {config.min_units} (case, seed) units")
    digests = {}
    for r in runs:
        d = r.get("input_digests")
        if d is None:
            if config.require_input_digests:
                problems.append(f"{r.get('engine')}/{r.get('case')}: input digests are required but missing")
            continue
        if not _valid_digests(d):
            problems.append(
                f"{r.get('engine')}/{r.get('case')}: input digests must be a non-empty string mapping")
            continue
        prior = digests.setdefault(r.get("case"), d)
        if prior != d:
            problems.append(f"case {r.get('case')!r}: engines ran on different inputs (digest mismatch)")
    # De-duplicate repeated problem lines while keeping order.
    unique = list(dict.fromkeys(problems))
    if unique:
        raise ProtocolError(unique)
    return runs


# ------------------------------------------------------------------ analysis

def _round(value):
    return None if value is None else round(value, 6)


def _units(runs, engine):
    """(case, seed) -> list of that engine's repeats."""
    out = {}
    for r in runs:
        if r["engine"] == engine:
            out.setdefault((r["case"], r["seed"]), []).append(r)
    return out


def _quality(run, config):
    value = run.get(config.rmsd_kind)
    if config.rmsd_kind.endswith("sym") and config.exclude_inexact_symmetry and run.get("sym_exact") is False:
        return None
    return value


def _unit_time(rows):
    return statistics.fmean(r["wall_s"] for r in rows)


def _unit_ok(rows, config, threshold):
    """A unit succeeds only if every repeat completed and reached the threshold."""
    for r in rows:
        q = _quality(r, config)
        if r["status"] != "completed" or q is None or q > threshold:
            return False
    return True


def matched_quality(runs, config):
    base, cand = _units(runs, config.baseline), _units(runs, config.candidate)
    result = {}
    for threshold in config.quality_thresholds:
        ratios, both, only_cand, only_base, neither = [], 0, 0, 0, 0
        for unit in sorted(base):
            b_ok = _unit_ok(base[unit], config, threshold)
            c_ok = _unit_ok(cand[unit], config, threshold)
            if b_ok and c_ok:
                both += 1
                ratios.append(_unit_time(base[unit]) / _unit_time(cand[unit]))
            elif c_ok:
                only_cand += 1
            elif b_ok:
                only_base += 1
            else:
                neither += 1
        entry = {"threshold_angstrom": threshold, "units": len(base), "both_succeed": both,
                 "only_candidate_succeeds": only_cand, "only_baseline_succeeds": only_base,
                 "neither_succeeds": neither}
        if ratios:
            entry["geometric_mean_runtime_ratio"] = _round(math.exp(statistics.fmean(map(math.log, ratios))))
            entry["median_runtime_ratio"] = _round(statistics.median(ratios))
            entry["min_runtime_ratio"] = _round(min(ratios))
            entry["max_runtime_ratio"] = _round(max(ratios))
        else:
            entry["geometric_mean_runtime_ratio"] = None
            entry["reason"] = "no unit where both engines reach the threshold"
        result[f"{threshold:g}"] = entry
    return {"definition": "baseline_time / candidate_time over units both engines solve; >1 means "
                          "the candidate is faster", "by_threshold": result}


def fixed_time(runs, config):
    out = {}
    for engine in (config.baseline, config.candidate):
        units = _units(runs, engine)
        rows = {}
        for budget in config.time_budgets_s:
            ok = sum(
                1 for rs in units.values()
                if _unit_ok(rs, config, config.success_rmsd) and all(r["wall_s"] <= budget for r in rs))
            rows[f"{budget:g}"] = {"successes": ok, "units": len(units), "rate": _round(ok / len(units))}
        out[engine] = rows
    return {"rmsd_threshold_angstrom": config.success_rmsd, "rmsd_kind": config.rmsd_kind,
            "denominator": "all (case, seed) units; failures and timeouts count as misses",
            "by_engine": out}


def symmetry_vs_raw(runs, config):
    out = {}
    for engine in (config.baseline, config.candidate):
        deltas, flips, inexact, unavailable = [], 0, 0, 0
        for r in runs:
            if r["engine"] != engine or r["status"] != "completed":
                continue
            if r.get("top1_raw") is None or r.get("top1_sym") is None:
                unavailable += 1
                continue
            if r.get("sym_exact") is False:
                inexact += 1
                if config.exclude_inexact_symmetry:
                    continue
            deltas.append(r["top1_raw"] - r["top1_sym"])
            if r["top1_raw"] > config.success_rmsd >= r["top1_sym"]:
                flips += 1
        out[engine] = {
            "pairs": len(deltas), "unavailable": unavailable, "inexact_symmetry": inexact,
            "mean_delta_angstrom": _round(statistics.fmean(deltas)) if deltas else None,
            "max_delta_angstrom": _round(max(deltas)) if deltas else None,
            "success_flips_raw_to_sym": flips}
    return out


def seed_variance(runs, config):
    out = {}
    for engine in (config.baseline, config.candidate):
        per_case = {}
        for (case, _), rows in _units(runs, engine).items():
            q = [_quality(r, config) for r in rows if r["status"] == "completed"]
            per_case.setdefault(case, []).append(
                (statistics.fmean(q) if q and None not in q else None, _unit_time(rows),
                 _unit_ok(rows, config, config.success_rmsd)))
        cases = {}
        for case in sorted(per_case):
            vals = per_case[case]

            def stats(xs):
                xs = [x for x in xs if x is not None]
                if len(xs) < 2:
                    return {"n": len(xs), "mean": _round(xs[0]) if xs else None, "stdev": None,
                            "reason": "fewer than 2 seeds"}
                mean = statistics.fmean(xs)
                sd = statistics.stdev(xs)
                return {"n": len(xs), "mean": _round(mean), "stdev": _round(sd),
                        "cv": _round(sd / mean) if mean else None,
                        "min": _round(min(xs)), "max": _round(max(xs))}
            cases[case] = {"rmsd_angstrom": stats([v[0] for v in vals]),
                           "wall_seconds": stats([v[1] for v in vals]),
                           "success_rate": _round(sum(v[2] for v in vals) / len(vals)),
                           "seeds": len(vals)}
        out[engine] = cases
    return {"stdev": "sample standard deviation (n-1) across seeds", "by_engine": out}


def analyze(runs, config, declared_runs=None, expected_units=None):
    """Validate, then compute every protocol quantity. Pure and deterministic."""
    validate(runs, config, declared_runs, expected_units=expected_units)
    scope = [r for r in runs if r["engine"] in (config.baseline, config.candidate)]
    first = scope[0]
    timing_sources = {
        eng: sorted({r["timing_source"] for r in scope if r["engine"] == eng and r.get("timing_source")})
        for eng in (config.baseline, config.candidate)
    }
    limits = [
        "quality is RMSD to a crystal pose, not binding affinity",
        "timings come from the recorded runs; hardware and effort settings are not normalized",
        "symmetry values are graph-label diagnostics unless sym_exact is true",
        "repeated seeds are not independent trials of an algorithm's variance across inputs",
    ]
    if (timing_sources[config.baseline] and timing_sources[config.candidate]
            and timing_sources[config.baseline] != timing_sources[config.candidate]):
        limits.append("baseline and candidate timings use different recorded timing fields")
    return {
        "schema": SCHEMA,
        "baseline": config.baseline, "candidate": config.candidate,
        "scoring_profile": first["profile"],
        "units": len({(r["case"], r["seed"]) for r in scope if r["engine"] == config.baseline}),
        "runs_analyzed": len(scope),
        "ignored_engines": sorted({r["engine"] for r in runs} - {config.baseline, config.candidate}),
        "timing_sources_by_engine": timing_sources,
        "matched_quality": matched_quality(scope, config),
        "fixed_time_success": fixed_time(scope, config),
        "symmetry_vs_raw": symmetry_vs_raw(scope, config),
        "seed_variance": seed_variance(scope, config),
        "limits": limits,
    }


def to_json(result):
    return json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"


# ----------------------------------------------------------------------- CLI

def _load(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(64 * 1024 * 1024 + 1)
    if len(raw) > 64 * 1024 * 1024:
        raise ProtocolError([f"{path}: input exceeds 64 MiB"])
    return json.loads(raw)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--report", nargs="+", required=True,
                   help="fd-engine-latency-v1 reports and/or one fd008 manifest")
    p.add_argument("--fd008-profile", default="vina")
    p.add_argument("--baseline", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--success-rmsd", type=float, default=2.0)
    p.add_argument("--rmsd-kind", choices=RMSD_KINDS, default="top1_raw")
    p.add_argument("--quality-thresholds", nargs="+", type=float)
    p.add_argument("--time-budgets", nargs="+", type=float, default=[1, 2, 5, 10, 30, 60])
    p.add_argument("--expected-profile")
    p.add_argument("--expected-runs", type=int)
    p.add_argument("--no-require-digests", action="store_true")
    p.add_argument("--exclude-inexact-symmetry", action="store_true")
    p.add_argument("--out")
    args = p.parse_args(argv)
    try:
        runs = []
        expected_units = set()
        has_expected_units = False
        declared_sum = 0
        all_docs_declared = True
        per_doc_problems = []
        for path in args.report:
            doc = _load(path)
            if doc.get("schema") == "fd-engine-latency-v1":
                part = runs_from_latency_report(doc)
            else:
                part = runs_from_fd008(doc, args.fd008_profile)
            runs += part
            doc_declared, doc_units = declared_from_doc(doc, args.fd008_profile)
            if doc_declared is not None:
                if doc_declared != len(part):
                    per_doc_problems.append(
                        f"{path}: declared {doc_declared} runs but {len(part)} rows present")
                declared_sum += doc_declared
            else:
                all_docs_declared = False
            if doc_units is not None:
                expected_units |= doc_units
                has_expected_units = True
        if per_doc_problems:
            raise ProtocolError(per_doc_problems)
        declared_runs = (
            args.expected_runs
            if args.expected_runs is not None
            else (declared_sum if all_docs_declared else None)
        )
        config = Config(args.baseline, args.candidate, args.success_rmsd, args.rmsd_kind,
                        args.quality_thresholds, args.time_budgets, args.expected_profile,
                        not args.no_require_digests, args.exclude_inexact_symmetry)
        text = to_json(analyze(
            runs,
            config,
            declared_runs=declared_runs,
            expected_units=(expected_units if has_expected_units else None),
        ))
    except (ProtocolError, OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.out:
        out = Path(args.out)
        if out.exists():
            print(f"error: {out} exists; refusing to overwrite", file=sys.stderr)
            return 2
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=out.parent,
                prefix=f".{out.name}.tmp-",
                delete=False,
            ) as handle:
                tmp_path = Path(handle.name)
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.link(tmp_path, out)
        except FileExistsError:
            print(f"error: {out} exists; refusing to overwrite", file=sys.stderr)
            return 2
        except OSError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
