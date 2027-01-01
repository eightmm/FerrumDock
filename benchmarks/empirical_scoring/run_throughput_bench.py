#!/usr/bin/env python3
"""P9 real GPU/CPU cold-process throughput, memory, and G0/G1 overhead benchmark.

Requires GNU time (--time-bin, FD_GNU_TIME, or time on PATH, in that order).
Use --cpu-only for an explicit CPU-only subset, never an implicit fallback.
Measures:
  1. G0 OFF overhead: 5 interleaved repeats of pinned baseline binary vs new
     binary (`--pose-ranking default`) on CPU and CUDA `dock` (10gs, 1stp).
  2. G1 ON overhead: 5 interleaved repeats of `--pose-ranking default` vs
     `--pose-ranking empirical-core-v1` on CPU and CUDA `dock` (10gs, 1stp).
  3. Screening throughput: CUDA `screen` at 1, 32, 256 ligands (warmup + repeated
     runs), reporting ligands/s, median/max wall time (p95 only with at least 100
     samples), peak Host RSS and sampled per-process peak VRAM.

Every sample is a new process, so it includes driver initialization and module
loading. The warmup can only warm OS and driver caches; nothing here measures a
resident service (`resident-wide@1` names the search policy, not the process).

Fails closed: an unsupported option, failed or invalid warmup or sample, or CPU
fallback gives a non-zero exit. Each attempt's command, return code, stdout and
stderr stay under `--out-dir`.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
P95_MIN_SAMPLES = 100
VRAM_INTERVAL_S = 0.1
OOM_PATTERN = re.compile(
    r"CUDA error 2\b|out of memory|OUT_OF_MEMORY|memory allocation of \d+ bytes failed|Cannot allocate memory",
    re.IGNORECASE,
)


class AttemptFailed(RuntimeError):
    pass


def p95(samples: list[float]) -> float | None:
    """Nearest-rank p95; require at least 100 independent process launches."""
    if len(samples) < P95_MIN_SAMPLES:
        return None
    return sorted(samples)[(95 * len(samples) + 99) // 100 - 1]


def kill_group(pgid: int) -> None:
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def process_vram_mib(pgid: int) -> int:
    """Device memory now held by processes in this group; 0 if none is visible."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return 0
    total = 0
    for line in out.splitlines():
        try:
            pid, mib = (int(field) for field in line.split(","))
            if os.getpgid(pid) == pgid:
                total += mib
        except (ValueError, OSError):
            pass
    return total


def child_rss_kib(time_pid: int):
    """Current RSS of the single screen child of GNU time, not the wrapper."""
    try:
        children = Path(f'/proc/{time_pid}/task/{time_pid}/children').read_text().split()
        if len(children) == 1 and os.getpgid(int(children[0])) == time_pid:
            status = Path(f'/proc/{children[0]}/status').read_text()
            match = re.search(r'^VmRSS:\s+(\d+) kB$', status, re.MULTILINE)
            if match:
                return int(match[1])
    except OSError:
        pass
    return None


def peak_rss_mib(path: Path):
    text = path.read_text(errors='replace') if path.is_file() else ''
    match = re.search(r'Maximum resident set size.*:\s*(\d+)', text)
    return int(match[1]) / 1024 if match else None


def timer_command(requested=None):
    name = requested if requested is not None else os.environ.get('FD_GNU_TIME', 'time')
    return shutil.which(name) or str(name)


class Runner:
    def __init__(self, out_dir: Path, timeout_s: float, time_bin=None) -> None:
        self.out_dir = out_dir
        self.timeout_s = timeout_s
        self.count = 0
        self.timer = timer_command(time_bin)
        self.timer_version = None
        self.failed_attempts = []
        (out_dir / "attempts").mkdir(parents=True, exist_ok=True)

    def publish(self, record):
        if record['peak_rss_mib'] is None:
            record['rss_reason'] = 'no-gnu-time-report'
        if record['peak_process_vram_mib'] is None:
            record['vram_reason'] = 'no-process-sample' if record['vram_requested'] else 'not-requested'
        with (self.out_dir / 'attempts.jsonl').open('a') as log:
            log.write(json.dumps(record, allow_nan=False) + '\n')
        if record['status'] != 'ok':
            self.failed_attempts.append(record)
            raise AttemptFailed(f"{record['name']}: {record['status']} rc={record['returncode']} "
                                f"{record['error']} (see {record['stderr']})")
        return record

    def failed_start(self, name, cmd, stem, exc, rc=None):
        status = 'timeout' if isinstance(exc, subprocess.TimeoutExpired) else 'launch_error'
        error = f'{type(exc).__name__}: {exc}'
        (self.out_dir / f'{stem}.stderr').write_text(error + '\n')
        if name == 'preflight-time':
            self.count += 1
        return self.publish(dict(name=name, cmd=cmd, status=status, error=error, returncode=rc,
                                 stdout=None, stderr=f'{stem}.stderr', wall_ms=None, wall_reason='not-completed',
                                 peak_rss_mib=None, peak_process_vram_mib=None, vram_samples=0, vram_requested=False))

    def check_timer(self):
        if self.timer_version is not None:
            return
        cmd = [self.timer, '--version']
        rc = None
        try:
            def probe():
                return subprocess.run(cmd, capture_output=True, text=True, timeout=5,
                                      env={**os.environ, 'LC_ALL': 'C'})
            result = probe()
            rc = result.returncode
            require(rc == 0 and 'gnu time' in result.stdout.lower(), 'GNU time required: ' + result.stderr)
            version = result.stdout.splitlines()[0]
            path = self.out_dir / 'attempts/preflight-time.time'
            cmd = [self.timer, '-v', '-o', str(path), sys.executable, '-I', '-c', 'print(173)']
            rc = None
            result = probe()
            rc = result.returncode
            require(rc == 0 and result.stdout.strip() == '173' and peak_rss_mib(path),
                    'GNU time -v -o did not report RSS: ' + result.stderr)
            self.timer_version = version
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            self.failed_start('preflight-time', cmd, 'attempts/preflight-time', exc, rc)

    def attempt(self, name: str, cmd: list[str], validate=None, *, vram: bool = False,
                keep: tuple[Path, ...] = (), trace_memory: bool = False) -> dict:
        """Run once, preserve the evidence, and raise unless it is valid."""
        self.check_timer()
        self.count += 1
        stem = f"attempts/{self.count:04d}-{name}"
        stdout, stderr = self.out_dir / f"{stem}.stdout", self.out_dir / f"{stem}.stderr"
        rss_file = self.out_dir / f"{stem}.time"
        samples: list[int] = []
        done, timed_out = threading.Event(), threading.Event()
        with stdout.open("wb") as out, stderr.open("wb") as err:
            t0 = time.perf_counter()
            launch = [self.timer, '-v', '-o', str(rss_file), *cmd]
            try:
                proc = subprocess.Popen(launch, stdout=out, stderr=err, start_new_session=True,
                                        env={**os.environ, 'LC_ALL': 'C'})
            except (OSError, ValueError) as exc:
                return self.failed_start(name, launch, stem, exc)

            def expire() -> None:
                timed_out.set()
                kill_group(proc.pid)

            trace_errors = []

            def sample() -> None:
                try:
                    trace = (self.out_dir / f'{stem}.memory.tsv').open('x') if trace_memory else None
                    try:
                        if trace:
                            print('elapsed_s\trss_kib\tvram_mib', file=trace)
                        while True:
                            used = process_vram_mib(proc.pid)
                            if used:
                                samples.append(used)
                            if trace:
                                print(time.perf_counter()-t0, child_rss_kib(proc.pid) or '', used or '',
                                      sep='\t', file=trace, flush=True)
                            if done.wait(1.0 if trace else VRAM_INTERVAL_S):
                                return
                    finally:
                        if trace:
                            trace.close()
                except OSError as exc:
                    trace_errors.append(str(exc))

            timer = threading.Timer(self.timeout_s, expire)
            sampler = threading.Thread(target=sample)
            try:
                timer.start()
                if vram:
                    sampler.start()
                proc.wait()  # blocking wait: a timed wait would quantize wall time
                wall_ms = (time.perf_counter() - t0) * 1000.0
            finally:
                timer.cancel()
                done.set()
                if proc.poll() is None:
                    kill_group(proc.pid)
                    proc.wait()
                if sampler.is_alive():
                    sampler.join()

        try:
            rss = peak_rss_mib(rss_file)
        except OSError as exc:
            rss = None
            trace_errors.append(str(exc))
        record = {
            "name": name, "cmd": cmd, "returncode": proc.returncode, "status": "ok",
            "wall_ms": wall_ms, "stdout": f"{stem}.stdout", "stderr": f"{stem}.stderr",
            "peak_rss_mib": rss or None, "vram_requested": vram, "timer": self.timer,
            "peak_process_vram_mib": max(samples, default=None), "vram_samples": len(samples),
        }
        for path in keep:
            try:
                if path.is_file():
                    shutil.copyfile(path, self.out_dir / f"{stem}.{path.name}")
            except OSError as exc:
                trace_errors.append(str(exc))
        if timed_out.is_set() or proc.returncode != 0:
            text = stderr.read_text(errors="replace") + stdout.read_text(errors="replace")
            record["status"] = ("timeout" if timed_out.is_set()
                                else "oom" if OOM_PATTERN.search(text) else "nonzero_exit")
            record['error'] = (f'timeout after {self.timeout_s}s' if timed_out.is_set()
                               else text.strip()[-512:] or f'exit {proc.returncode}')
        else:
            try:
                if trace_errors or (trace_memory and not samples):
                    raise ValueError(f'incomplete evidence: {trace_errors}')
                if not record["peak_rss_mib"]:
                    raise ValueError("peak RSS was not measured")
                if validate:
                    validate(record)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                record["status"] = "invalid_output"
                record["error"] = f"{type(error).__name__}: {error}"
        return self.publish(record)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def preflight(runner: Runner, name: str, binary: Path, command: list[str]) -> None:
    """Every option we are about to pass must appear in the binary's own help."""
    def validate(record: dict) -> None:
        text = (runner.out_dir / record["stdout"]).read_text()
        known = set(re.findall(r"--[a-z0-9][a-z0-9-]*", text))
        missing = sorted({a for a in command if a.startswith("--")} - known)
        require(not missing, f"{binary} {command[0]} does not support {', '.join(missing)}")

    runner.attempt(f"preflight-{name}", [str(binary), command[0], "--help"], validate)


def check_dock(out: Path, backend: str) -> None:
    manifest = json.loads((out / "manifest.json").read_text())
    require(manifest["status"] == "completed", f"dock status is {manifest['status']!r}")
    used = manifest["configuration"]["backend"]
    require(used == backend, f"requested {backend} but manifest records backend {used!r}")


def check_screen(out: Path, task_ids: list[str], record: dict) -> None:
    batch = json.loads((out / "batch_manifest.json").read_text())
    require(batch["schema_version"] == "fd-screen-batch-v1", "unknown batch manifest schema")
    config = batch["configuration"]
    require(config["backend"] == "cuda" and bool(config["device_ordinals"])
            and config["cuda_mapping"] != "none" and config["cuda_kernels"] != "none",
            f"CPU fallback: batch manifest records backend {config['backend']!r}")
    total = len(task_ids)
    counts = batch["accounting"]
    require((counts["tasks_total"], counts["completed"], counts["failed"], counts["cancelled"])
            == (total, total, 0, 0), f"incomplete batch for {total} tasks: {counts}")
    with (out / "batch_summary.tsv").open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))
    require(sorted(row["task_id"] for row in rows) == sorted(task_ids),
            f"batch_summary.tsv has {len(rows)} rows that do not match the {total} tasks")
    require(all(row["status"] == "completed" and int(row["modes_written"]) > 0
                and math.isfinite(float(row['best_reported_score'])) for row in rows),
            "batch_summary.tsv has a task without completed poses")
    db = out / 'results.parquet'
    size = db.stat().st_size
    with db.open('rb') as stream:
        require(size > 12 and stream.read(4) == b'PAR1', 'missing or truncated Parquet header')
        stream.seek(-8, 2)
        footer = int.from_bytes(stream.read(4), 'little')
        require(0 < footer <= size - 12 and stream.read(4) == b'PAR1', 'invalid Parquet footer')
        stream.seek(0)
        require(hashlib.file_digest(stream, 'sha256').hexdigest() == batch['result_db_sha256'], 'DB digest mismatch')
    batches = batch.get('batches')
    require(isinstance(batches, dict) and 'workspace_oom_splits' in batches, 'invalid batches summary')
    splits = batches['workspace_oom_splits']
    require(type(splits) is int and splits >= 0, 'invalid split counter')
    record['workspace_oom_splits'] = splits
    retries = batches.get('workspace_oom_exact_retries', 0)
    require(type(retries) is int and retries >= 0, 'invalid exact retry counter')
    record['workspace_oom_exact_retries'] = retries
    grid_retries = batches.get('grid_oom_exact_retries', 0)
    require(type(grid_retries) is int and grid_retries >= 0, 'invalid grid exact retry counter')
    record['grid_oom_exact_retries'] = grid_retries


def dock_command(cpx: str, backend: str) -> list[str]:
    f = REPO / "fixtures/pdb_complexes" / cpx
    return [
        "dock",
        "--receptor", str(f / "receptor.fdmol"),
        "--ligand", str(f / "ligand.fdmol"),
        "--box-json", str(f / "box.json"),
        "--backend", backend,
        "--scoring", "vina",
        "--seed", "42",
        "--exhaustiveness", "8",
        "--mc-steps", "8",
        "--local-evals", "64",
        "--cpu-threads", "1",
        "--overwrite",
    ]


def screen_command(manifest: Path) -> list[str]:
    return [
        "screen",
        "--manifest", str(manifest),
        "--backend", "cuda",
        "--scoring", "vina",
        "--policy-preset", "resident-wide@1",
        "--exhaustiveness", "16",
        "--mc-steps", "8",
        "--local-evals", "64",
        "--num-modes", "3",
        "--result-db",
    ]


EMPIRICAL = ["--pose-ranking", "empirical-core-v1"]


def bench_dock(runner: Runner, args, tmp: Path, cpx: str, backend: str, results: dict) -> None:
    common = dock_command(cpx, backend)
    arms = [("base", args.base_bin, []), ("new", args.new_bin, []), ("emp", args.new_bin, EMPIRICAL)]

    def run(arm, label: str) -> float:
        tag, binary, extra = arm
        name = f"dock-{cpx}-{backend}-{tag}-{label}"
        out = tmp / name
        return runner.attempt(
            name, [str(binary), *common, *extra, "--out-dir", str(out)],
            lambda _: check_dock(out, backend),
            vram=backend == "cuda", keep=(out / "manifest.json",),
        )["wall_ms"]

    for arm in arms:
        run(arm, "warmup")
    times: dict[str, list[float]] = {tag: [] for tag, _, _ in arms}
    for rep in range(5):
        for arm in arms if rep % 2 == 0 else arms[::-1]:
            times[arm[0]].append(run(arm, f"rep{rep}"))

    med_b, med_n, med_e = (statistics.median(times[t]) for t in ("base", "new", "emp"))
    g0_pct = 100.0 * (med_n - med_b) / med_b
    g1_pct = 100.0 * (med_e - med_n) / med_n
    samples = {tag: [round(x, 2) for x in values] for tag, values in times.items()}
    results["g0_off_overhead"].append({
        "complex": cpx, "backend": backend, "process_mode": "cold",
        "base_med_ms": round(med_b, 2), "new_med_ms": round(med_n, 2),
        "delta_pct": round(g0_pct, 2), "samples_base": samples["base"],
        "samples_new": samples["new"],
    })
    results["g1_on_overhead"].append({
        "complex": cpx, "backend": backend, "process_mode": "cold",
        "default_med_ms": round(med_n, 2), "emp_core_med_ms": round(med_e, 2),
        "delta_pct": round(g1_pct, 2), "samples_default": samples["new"],
        "samples_emp": samples["emp"],
    })
    print(f"[OVERHEAD] {cpx} {backend:4s} | G0 OFF: base={med_b:7.1f}ms new={med_n:7.1f}ms ({g0_pct:+5.2f}%) | G1 ON core_v1: {med_e:7.1f}ms ({g1_pct:+5.2f}%)")


def screen_manifest(tmp: Path, n_lig: int) -> tuple[Path, list[str]]:
    f = REPO / "fixtures/pdb_complexes/1stp"
    tasks = [
        {
            "task_id": f"task-{i:04d}",
            "seed": 42 + i,
            "receptor": str(f / "receptor.fdmol"),
            "ligand": str(f / "ligand.fdmol"),
            "box_json": str(f / "box.json"),
        }
        for i in range(n_lig)
    ]
    path = tmp / f"screen_{n_lig}.json"
    path.write_text(json.dumps({"schema_version": "fd-screen-manifest-v1", "tasks": tasks}))
    return path, [task["task_id"] for task in tasks]


def bench_screen(runner: Runner, args, tmp: Path, n_lig: int, repeats: int, results: dict) -> None:
    manifest, task_ids = screen_manifest(tmp, n_lig)
    command = [str(args.new_bin), *screen_command(manifest)]

    def run(label: str) -> dict:
        name = f"screen-{n_lig}-{label}"
        out = tmp / name
        return runner.attempt(
            name, [*command, "--out-dir", str(out)],
            lambda record: check_screen(out, task_ids, record),
            vram=True, keep=(out / "batch_manifest.json", out / "batch_summary.tsv"),
        )

    run("warmup")
    records = [run(f"rep{rep}") for rep in range(repeats)]
    wall_s = [r["wall_ms"] / 1000.0 for r in records]
    med_s = statistics.median(wall_s)
    tail = p95(wall_s)
    rss = max(r["peak_rss_mib"] for r in records)
    vram = max((r["peak_process_vram_mib"] for r in records if r["vram_samples"]), default=None)
    lig_per_s = n_lig / med_s
    results["cuda_screen_throughput"].append({
        "ligands": n_lig, "repeats": repeats, "process_mode": "cold",
        "samples_wall_s": [round(x, 3) for x in wall_s],
        "med_wall_s": round(med_s, 3),
        "p95_wall_s": None if tail is None else round(tail, 3),
        **({'p95_reason': 'fewer-than-100-launches'} if tail is None else {}),
        **({'vram_reason': 'no-process-sample'} if vram is None else {}),
        "max_wall_s": round(max(wall_s), 3),
        "cold_process_ligands_per_s": round(lig_per_s, 2),
        "peak_rss_mib": round(rss, 1),
        "peak_process_vram_mib": vram,
        "vram_samples": sum(r["vram_samples"] for r in records),
        "workspace_oom_splits": sum(r["workspace_oom_splits"] for r in records),
        "workspace_oom_exact_retries": sum(r["workspace_oom_exact_retries"] for r in records),
        "grid_oom_exact_retries": sum(r["grid_oom_exact_retries"] for r in records),
    })
    print(f"[CUDA SCREEN cold] n={n_lig:3d} | med={med_s:6.3f}s | {lig_per_s:7.2f} lig/s | peak_RSS={rss:6.1f} MiB | sampled_process_VRAM={'unavailable' if vram is None else f'{vram} MiB'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-bin", type=Path, default=REPO / "data/local/adv_scoring_baseline/ferrumdock-baseline")
    parser.add_argument("--new-bin", type=Path, default=REPO / "target/release/ferrumdock")
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    parser.add_argument("--out-dir", type=Path, default=REPO / f"benchmarks/results/p9_throughput_{stamp}",
                        help="new or empty directory")
    parser.add_argument('--time-bin', help='GNU time executable (default FD_GNU_TIME or time on PATH)')
    parser.add_argument('--cpu-only', action='store_true', help='explicit CPU dock-only validation; no CUDA statistics')
    parser.add_argument("--timeout-s", type=float, default=900.0, help="limit for each attempt")
    parser.add_argument("--screen-repeats", type=int,
                        help=f"samples per screen size (default 5, 5, 3; p95 needs {P95_MIN_SAMPLES})")
    args = parser.parse_args()
    if not math.isfinite(args.timeout_s) or not args.timeout_s > 0 or (args.screen_repeats is not None and args.screen_repeats < 1):
        parser.error("--timeout-s and --screen-repeats must be positive")

    out_dir = args.out_dir
    if out_dir.exists() and any(out_dir.iterdir()):
        parser.error(f"--out-dir {out_dir} is not empty; earlier evidence is never overwritten")
    runner = Runner(out_dir, args.timeout_s, args.time_bin)
    failures: list[str] = []
    results = {
        "status": "failed", "failures": failures,
        "process_model": "cold: every sample is a new process; no resident-process measurement",
        "g0_off_overhead": [], "g1_on_overhead": [], "cuda_screen_throughput": [],
    }

    try:
        runner.check_timer()
        with tempfile.TemporaryDirectory(prefix='fd-p9-bench-') as tmp_s:
            run_cells(runner, args, results, tmp_s)
    except (AttemptFailed, OSError, ValueError) as error:
        failures.append(str(error))
    results.update(timer=runner.timer, timer_version=runner.timer_version, cpu_only=args.cpu_only,
                   attempts=runner.count, status='failed' if failures else 'ok')
    results['failed_attempts'] = runner.failed_attempts
    results['missing_cells'] = (2 if args.cpu_only else 7) - len(results['g0_off_overhead']) - len(results['cuda_screen_throughput'])
    (out_dir / 'summary.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    print(f"Wrote {out_dir / 'summary.json'}")
    for failure in failures:
        print(f'[FAIL] {failure}', file=sys.stderr)
    return 1 if failures else 0


def run_cells(runner, args, results, tmp_s):
    failures = results['failures']
    tmp = Path(tmp_s)
    dock = dock_command('10gs', 'cpu')
    checks = [('base-dock', args.base_bin, [*dock, '--out-dir']),
              ('new-dock', args.new_bin, [*dock, *EMPIRICAL, '--out-dir'])]
    if not args.cpu_only:
        checks.append(('new-screen', args.new_bin, [*screen_command(tmp / 'unused'), '--out-dir']))
    for name, binary, command in checks:
        try:
            preflight(runner, name, binary, command)
        except AttemptFailed as error:
            failures.append(str(error))
    if failures:
        return

    # A failed cell publishes no statistics; other cells still collect evidence.
    backends = ('cpu',) if args.cpu_only else ('cpu', 'cuda')
    for cpx in ('10gs', '1stp'):
        for backend in backends:
            try:
                bench_dock(runner, args, tmp, cpx, backend, results)
            except AttemptFailed as error:
                failures.append(str(error))
    if not args.cpu_only:
        for n_lig, repeats in ((1, 5), (32, 5), (256, 3)):
            try:
                bench_screen(runner, args, tmp, n_lig, args.screen_repeats or repeats, results)
            except AttemptFailed as error:
                failures.append(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
