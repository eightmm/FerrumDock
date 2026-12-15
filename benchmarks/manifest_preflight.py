#!/usr/bin/env python3
"""Measure `screen --manifest` preflight rejection of synthetic late failures.

Preflight only: the last task repeats the first task_id, so the CLI must exit 2
before it opens any input or docks anything. No result here is a docking or
screening rate. Compare builds only on rows with equal `input_sha256` and
`root_path_bytes`: the CLI joins the temporary root onto every task path.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

# The CLI's own limits (crates/fd-cli/src/screen.rs). Beyond either one it exits 2
# for a different reason.
MAX_MANIFEST_BYTES = 64 * 1024 * 1024
MAX_TASKS = 1_000_000
FORMS = {"array": (b"[", b"]"),
         "object": (b'{"schema_version":"fd-screen-manifest-v1","tasks":[', b"]}")}
DIAGNOSTIC = b"error: duplicate task_id 'task-0000000'\n"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_count(count):
    if not 2 <= count <= MAX_TASKS:
        raise ValueError(f"task count {count} is outside 2..={MAX_TASKS}")


def write_manifest(path, count, form):
    """Stream count-1 distinct valid tasks, then one whose only defect is its reused ID."""
    check_count(count)
    head, tail = FORMS[form]
    size = len(head) + len(tail)
    with path.open("xb") as stream:
        stream.write(head)
        for index in range(count):
            task = dict(task_id=f"task-{index % (count - 1):07d}", receptor="receptors/r.fdmol",
                        ligand=f"ligands/l-{index:07d}.fdmol", box_json="boxes/b.json", seed=index)
            row = (b"," if index else b"") + json.dumps(task, separators=(",", ":")).encode("ascii")
            size += len(row)
            if size > MAX_MANIFEST_BYTES:
                raise ValueError(f"{count} {form} tasks exceed {MAX_MANIFEST_BYTES} manifest bytes")
            stream.write(row)
        stream.write(tail)


def launcher_peak_bytes():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) * 1024
    raise ValueError("/proc/self/status has no VmHWM")


def run_once(binary, root):
    """Time one rejection of root/manifest.json. Raise unless it is exactly the expected one."""
    output = root / "out"
    with (root / "stdout").open("wb") as out, (root / "stderr").open("wb") as err:
        start = time.perf_counter()
        process = subprocess.Popen(
            [str(binary), "screen", "--manifest", str(root / "manifest.json"),
             "--out-dir", str(output), "--backend", "cpu"],
            stdin=subprocess.DEVNULL, stdout=out, stderr=err)
        _, status, usage = os.wait4(process.pid, 0)
        seconds = time.perf_counter() - start
    process.returncode = code = os.waitstatus_to_exitcode(status)
    with (root / "stderr").open("rb") as stream:
        message = stream.read(4096)
    if code != 2 or message != DIAGNOSTIC or (root / "stdout").stat().st_size:
        raise ValueError(f"not the expected preflight rejection: exit {code}, stderr {message!r}")
    if os.path.lexists(output) or set(os.listdir(root)) != {"manifest.json", "stdout", "stderr"}:
        raise ValueError("preflight rejection left output behind")
    # Linux carries the launcher's peak RSS across exec into the child's ru_maxrss, so a
    # value at or below the launcher's own peak says nothing about the CLI.
    peak, floor = usage.ru_maxrss * 1024, launcher_peak_bytes()
    return dict(elapsed_seconds=seconds, peak_rss_bytes=peak if peak > floor else None,
                wait4_maxrss_bytes=peak, launcher_floor_bytes=floor)


def measure(binary, counts, repeats, report):
    if sys.platform != "linux":
        raise ValueError("per-child peak RSS requires Linux wait4 accounting")
    if repeats < 1:
        raise ValueError("repeats must be positive")
    for count in counts:
        check_count(count)
    binary = binary.resolve(strict=True)
    report["binary_sha256"] = digest(binary)
    for count in counts:
        for form in FORMS:
            with tempfile.TemporaryDirectory(prefix="fd-manifest-preflight-") as tmp:
                root = Path(tmp)
                manifest = root / "manifest.json"
                write_manifest(manifest, count, form)
                row = dict(tasks=count, form=form, input_bytes=manifest.stat().st_size,
                           input_sha256=digest(manifest), root_path_bytes=len(os.fsencode(root)),
                           outcome="failed", runs=[])
                report["rows"].append(row)
                for _ in range(repeats):
                    row["runs"].append(run_once(binary, root))
                if digest(manifest) != row["input_sha256"]:
                    raise ValueError("manifest changed during measurement")
            seconds = [run["elapsed_seconds"] for run in row["runs"]]
            row.update(outcome="rejected_duplicate_task_id_exit_2",
                       elapsed_seconds=dict(min=min(seconds), median=statistics.median(seconds),
                                            max=max(seconds)))
    if digest(binary) != report["binary_sha256"]:
        raise ValueError("binary changed during measurement")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", required=True, type=Path, help="explicit ferrumdock executable")
    parser.add_argument("--out", required=True, type=Path, help="new JSON report")
    parser.add_argument("--tasks", type=int, nargs="+", default=[1_000, 10_000, 100_000],
                        help="manifest task counts (default: 1000 10000 100000; smoke: 8)")
    parser.add_argument("--repeats", type=int, default=5, help="runs per manifest (default: 5)")
    args = parser.parse_args(argv)
    report = dict(schema="fd-manifest-preflight-v1", scope="preflight_only", status="failed", rows=[])
    with args.out.open("x") as stream:
        try:
            measure(args.binary, args.tasks, args.repeats, report)
            report["status"] = "passed"
        except (OSError, ValueError, KeyboardInterrupt) as exc:
            report["error"] = str(exc) or type(exc).__name__
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report.get("error", "preflight passed"), file=sys.stderr)
    return int(report["status"] != "passed")


if __name__ == "__main__":
    sys.exit(main())
