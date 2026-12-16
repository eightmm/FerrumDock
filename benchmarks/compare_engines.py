"""Independent prepared-input single-complex/optimizer benchmark runner.

No shell, no downloads. Compare observed wall time and pose quality, NOT
equal scientific effort merely because flags have identical spelling.
"""
import argparse
import hashlib
import itertools
import json
import math
import os
import platform
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures/pdb_complexes"
MAX_POSE_BYTES = 64 * 1024 * 1024
COOPERATIVE = "steric-cooperative-v1"
COOPERATIVE_ENGINE = f"fd-{COOPERATIVE}"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def executable(value):
    path = Path(value).expanduser()
    resolved = str(path.resolve()) if path.is_file() else shutil.which(value)
    if resolved is None or not Path(resolved).is_file():
        raise ValueError(f"executable not found: {value}")
    return str(Path(resolved).resolve())


def probe(argv):
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=20, check=False)
        return {"exit": result.returncode, "stdout": result.stdout[:16000], "stderr": result.stderr[:16000]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": str(exc)}


def parse_atom(line):
    if len(line) < 78:
        raise ValueError("truncated PDBQT atom record")
    serial = int(line[6:11])
    identity = (line[12:16].strip(), line[77:].strip())
    position = tuple(float(line[i:i+8]) for i in (30, 38, 46))
    if not all(math.isfinite(v) for v in position):
        raise ValueError("nonfinite coordinate")
    return serial, identity, position


def parse_poses(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_POSE_BYTES + 1)
    if len(raw) > MAX_POSE_BYTES:
        raise ValueError("pose output exceeds limit")
    poses, atoms, model, score = [], {}, None, None

    def close():
        nonlocal atoms, score
        if not atoms:
            raise ValueError("empty pose")
        poses.append((atoms, score))
        atoms, score = {}, None

    for line in raw.decode("ascii").splitlines():
        if line.startswith("MODEL"):
            if model is not None or atoms:
                raise ValueError("nested or mixed MODEL")
            model = line
        elif line.startswith("ENDMDL"):
            if model is None:
                raise ValueError("unmatched ENDMDL")
            close()
            model = None
        elif line.startswith("REMARK VINA RESULT:"):
            score = float(line.split()[3])
            if not math.isfinite(score):
                raise ValueError("nonfinite score")
        elif line.startswith(("ATOM  ", "HETATM")):
            serial, identity, position = parse_atom(line)
            if serial in atoms:
                raise ValueError("duplicate pose atom serial")
            atoms[serial] = (identity, position)
    if model is not None:
        raise ValueError("unterminated MODEL")
    if atoms:
        if poses:
            raise ValueError("atom records outside MODEL after multi-model output")
        close()
    if not poses:
        raise ValueError("no poses")
    return poses


AD_TYPE_TO_ELEMENT = {
    "C": "C", "A": "C",
    "N": "N", "NA": "N",
    "O": "O", "OA": "O",
    "P": "P",
    "S": "S", "SA": "S",
    "H": "H", "HD": "H",
    "F": "F", "I": "I",
    "Mg": "MG", "Mn": "MN", "Zn": "ZN", "Ca": "CA", "Fe": "FE",
    "Cl": "CL", "Br": "BR",
    "Si": "SI", "At": "AT",
}


def ad_type_element(ad_type):
    """Element implied by a case-sensitive AutoDock4 atom type, or None."""
    return AD_TYPE_TO_ELEMENT.get(ad_type.strip())


def load_case(directory):
    directory = directory.resolve()
    paths = {name: directory / filename for name, filename in {
        "receptor": "receptor.pdbqt", "ligand": "ligand.pdbqt",
        "receptor_manifest": "receptor.fdmol", "ligand_manifest": "ligand.fdmol",
        "box": "box.json", "reference": "crystal_ligand_heavy.json",
    }.items()}
    box = json.loads(paths["box"].read_text())
    ref = json.loads(paths["reference"].read_text())
    base_poses = parse_poses(paths["ligand"])
    if len(base_poses) != 1:
        raise ValueError("reference ligand must have one pose")
    template = base_poses[0][0]
    heavy = sorted(a["serial"] for a in ref)
    if not heavy or len(set(heavy)) != len(heavy):
        raise ValueError("invalid reference atom list")
    expected_heavy = {i for i, (identity, _) in template.items() if identity[1] not in ("H", "HD")}
    if set(heavy) != expected_heavy:
        raise ValueError("reference heavy IDs disagree with prepared ligand")
    reference = {a["serial"]: tuple(a["coords"]) for a in ref}
    if any(not all(math.isfinite(v) for v in p) or len(p) != 3 for p in reference.values()):
        raise ValueError("invalid reference coordinates")
    for atom in ref:
        expected = ad_type_element(template[atom["serial"]][0][1])
        if expected is None or atom["element"].strip().upper() != expected:
            raise ValueError("reference element disagrees with prepared ligand")
        if math.dist(template[atom["serial"]][1], reference[atom["serial"]]) > 0.002:
            raise ValueError("reference coordinates disagree with prepared input")
    for field in ("center", "size"):
        values = box[field]
        if len(values) != 3 or not all(math.isfinite(v) for v in values):
            raise ValueError("invalid box")
        if field == "size" and min(values) <= 0:
            raise ValueError("nonpositive box")
    return paths, box, template, heavy, reference


def graph_permutations(manifest, template, heavy, limit=4096, node_limit=200000):
    """Diagnostic only: graph/label symmetry, not stereochemistry-aware.

    Full retained-atom graph preserves AD labels, declared formal charge and
    isotope plus explicit bonds. Missing formal charge or stereo can still
    allow a chemically invalid symmetry. The result is not a validated
    symmetry-corrected redocking metric until audited against source chemistry.
    """
    if len(template) > 200:
        return [tuple(heavy)], False
    metadata = {}
    adj = {serial: {} for serial in template}
    authoritative = False
    for line in manifest.read_text().splitlines():
        fields = line.split()
        if not fields or fields[0].startswith("#"):
            continue
        if fields[:2] == ["bond_source", "authoritative-graph"]:
            authoritative = True
        if fields[0] == "atom":
            serial = int(fields[1])
            props = dict(field.split("=", 1) for field in fields[2:])
            metadata[serial] = (props.get("formal_charge"), props.get("isotope"))
        elif fields[0] == "bond":
            a, b = map(int, fields[1:3])
            tag = fields[3]
            if a == b or b in adj[a]:
                raise ValueError("invalid graph bond")
            adj[a][b] = adj[b][a] = tag
    if not authoritative or (len(template) > 1 and not any(adj.values())):
        return [tuple(heavy)], False
    labels = {i: (identity[1], metadata.get(i, (None, None))) for i, (identity, _) in template.items()}
    signatures = {
        i: (labels[i], tuple(sorted((tag, repr(labels[j])) for j, tag in adj[i].items())))
        for i in template
    }
    choices = {i: [j for j in template if signatures[i] == signatures[j]] for i in template}
    order = sorted(template, key=lambda i: (len(choices[i]), -len(adj[i]), i))
    mapping, used = {}, set()
    projections = {tuple(heavy)}
    visits = 0
    exact = True

    def walk(k):
        nonlocal visits, exact
        if not exact:
            return
        visits += 1
        if visits > node_limit or len(projections) >= limit:
            exact = False
            return
        if k == len(order):
            projections.add(tuple(mapping[i] for i in heavy))
            return
        i = order[k]
        for j in sorted(choices[i], key=lambda v: (v != i, v)):
            if j in used or any(adj[i].get(a) != adj[j].get(b) for a, b in mapping.items()):
                continue
            mapping[i] = j
            used.add(j)
            walk(k + 1)
            used.remove(j)
            del mapping[i]
            if not exact:
                break
    walk(0)
    return sorted(projections), exact


def evaluate_poses(path, template, heavy, reference, permutations, graph_exact):
    rows = []
    for rank, (atoms, score) in enumerate(parse_poses(path), 1):
        heavy_ids = {i for i, (identity, _) in atoms.items() if identity[1] not in ("H", "HD")}
        if heavy_ids != set(heavy):
            raise ValueError("output heavy serial set differs; explicit external atom mapping required")
        for i in heavy:
            if atoms[i][0] != template[i][0]:
                raise ValueError(f"output atom name/type mismatch at serial {i}")
        def rmsd(mapping):
            return math.sqrt(sum(math.dist(reference[i], atoms[j][1]) ** 2
                                 for i, j in zip(heavy, mapping)) / len(heavy))
        rows.append({"rank": rank, "reported_score": score,
                     "direct_rmsd_angstrom": rmsd(heavy),
                     "graph_symmetry_diagnostic_angstrom": min(rmsd(p) for p in permutations)})
    return {"poses": rows, "top1_direct": rows[0]["direct_rmsd_angstrom"],
            "best_direct": min(r["direct_rmsd_angstrom"] for r in rows),
            "top1_graph_diagnostic": rows[0]["graph_symmetry_diagnostic_angstrom"],
            "best_graph_diagnostic": min(r["graph_symmetry_diagnostic_angstrom"] for r in rows),
            "graph_enumeration_complete": graph_exact,
            "graph_permutations": len(permutations)}


def commands(engine, exe, paths, box, out, seed, cfg):
    if engine.startswith("fd-"):
        optimizer = "opt00" if engine == COOPERATIVE_ENGINE else engine.split("-", 1)[1]
        search = ["--mc-steps", str(cfg.fd_steps)]
        if engine == COOPERATIVE_ENGINE:
            search = ["--policy-preset", COOPERATIVE]
        if getattr(cfg, "fd_steric_comparison_cap", None) is not None:
            if cfg.fd_backend == "cuda":
                if engine != COOPERATIVE_ENGINE:
                    search += ["--resident-mc", "--benchmark-steric-control"]
                elif getattr(cfg, "fd_serial_promotion", False):
                    search.append("--benchmark-steric-control")
                ordinal = getattr(cfg, "fd_device_ordinal", None)
                if type(ordinal) is not int or not 0 <= ordinal < 2**31:
                    raise ValueError("paired CUDA requires a valid device ordinal")
                search += ["--device-ordinal", str(ordinal)]
            else:
                search += ["--cpu-threads", "1"]
            search += ["--search-evaluation-budget", str(cfg.fd_steric_comparison_cap)]
        argv = [exe, "dock", "--receptor", str(paths["receptor_manifest"]),
                "--ligand", str(paths["ligand_manifest"]), "--box-json", str(paths["box"]),
                "--out-dir", str(out / "dock"), "--backend", cfg.fd_backend,
                "--optimizer", optimizer, "--scoring", "vina", "--seed", str(seed),
                "--exhaustiveness", str(cfg.fd_chains), *search,
                "--local-evals", str(cfg.fd_local_evals), "--num-modes", str(cfg.modes)]
        return argv, out / "dock/poses.pdbqt"
    argv = [exe, "--receptor", str(paths["receptor"]), "--scoring", "vina",
            "--seed", str(seed), "--num_modes", str(cfg.modes)]
    for field in ("center", "size"):
        for axis, value in zip("xyz", box[field]):
            argv += [f"--{field}_{axis}", str(value)]
    if engine == "gnina":
        pose = out / "poses.pdbqt"
        argv += ["--ligand", str(paths["ligand"]), "--out", str(pose),
                 "--cnn_scoring", "none", "--no_gpu", "--addH", "false",
                 "--cpu", str(cfg.gnina_cpu), "--exhaustiveness", str(cfg.gnina_exhaustiveness)]
        return argv, pose
    # Use the actual Uni-Dock GPU-batch interface even for latency cases;
    # batch throughput requires a separate many-ligand workload.
    poses = out / "unidock"
    poses.mkdir()
    argv += ["--gpu_batch", str(paths["ligand"]), "--dir", str(poses),
             "--search_mode", cfg.unidock_mode]
    return argv, None


def check_gpu_pair(data, cfg, cooperative):
    cuda = data.get("cuda_execution")
    objective = data["objective"]
    ordinal = cuda.get("device_ordinal") if isinstance(cuda, dict) else None
    cc = cuda.get("compute_capability") if isinstance(cuda, dict) else None
    serial = getattr(cfg, "fd_serial_promotion", False)
    control = ("serial-promotion" if serial else None) if cooperative else "projected-mc"
    if (type(ordinal) is not int or ordinal != getattr(cfg, "fd_device_ordinal", None)
            or not 0 <= ordinal < 2**31
            or not isinstance(cuda.get("device_name"), str) or not cuda["device_name"].strip()
            or type(cuda.get("driver_version")) is not int or cuda["driver_version"] <= 0
            or not isinstance(cc, list) or len(cc) != 2
            or any(type(v) is not int or v < 0 for v in cc) or cc[0] == 0
            or type(cuda.get("batches_executed")) is not int or cuda["batches_executed"] < 1
            or cuda.get("ptx_source") != "rust-bundled"
            or not isinstance(cuda.get("ptx_sha256"), str)
            or len(cuda["ptx_sha256"]) != 64
            or not set(cuda["ptx_sha256"]) <= set("0123456789abcdef")
            or ("steric_control" in objective) != (control is not None)
            or objective.get("steric_control") != control
            or objective.get("grid_projection") != "search-box-v1"
            or objective.get("grid_spacing_angstrom") != 0.375):
        raise ValueError("unexpected device, PTX or grid in paired CUDA search")
    if cooperative:
        receipt = data["steric_cooperative"]
        epochs = receipt.get("resident_epochs")
        fields = ("interval_launches", "interval_htod_bytes", "interval_dtoh_bytes",
                  "observation_bytes_included", "checkpoint_htod_bytes", "checkpoint_copies",
                  "hard_solve_batches", "exploration_device_evaluations", "device_payload_bytes")
        attempts = ("fresh_restarts_attempted", "checkpoint_promotions_attempted",
                    "terminal_promotions_attempted")
        if (not isinstance(epochs, dict)
                or any(type(epochs.get(k)) is not int or epochs[k] < 0 for k in fields)
                or any(type(receipt.get(k)) is not int or receipt[k] < 0 for k in attempts)
                or not epochs["interval_launches"] or not epochs["device_payload_bytes"]
                or bool(epochs["checkpoint_htod_bytes"]) != bool(epochs["checkpoint_copies"])
                or epochs["interval_launches"] + epochs["hard_solve_batches"] != cuda["batches_executed"]
                or epochs["observation_bytes_included"] > epochs["interval_dtoh_bytes"]
                or epochs["exploration_device_evaluations"] !=
                    receipt["initialization_evaluations"] + receipt["mutation_evaluations"]):
            raise ValueError("invalid resident epoch accounting")
        solves = receipt["checkpoint_promotions_attempted"] + receipt["terminal_promotions_attempted"]
        groups = epochs["hard_solve_batches"] - receipt["fresh_restarts_attempted"]
        if not groups <= solves <= (1 if serial else 16) * groups:
            raise ValueError("unexpected hard solve batching")
    return cuda


def check_panel_device(row, expected):
    """Keep evidence on drift and invalidate the comparison even if docking succeeded."""
    cuda = row.get("cuda_execution")
    if cuda is None:
        return expected
    observed = (cuda["device_name"], cuda["driver_version"], tuple(cuda["compute_capability"]),
                cuda["ptx_sha256"])
    if expected is None:
        return observed
    if observed != expected:
        row["status"] = "failed"
        row["receipt_error"] = "CUDA device, driver or PTX changed within the panel"
        row.setdefault("error", row["receipt_error"])
    return expected


def paired_json(raw):
    # A nonfinite value anywhere in a retained object would abort the next
    # strict report write, losing this attempt and every subsequent pair.
    def finite_number(token):
        value = float(token)
        if not math.isfinite(value):
            raise ValueError("nonfinite number in paired search manifest")
        return value

    return json.loads(raw, parse_float=finite_number, parse_constant=finite_number)


def paired_work(run_dir, engine, seed, cfg, terminal_no_pose=False):
    """Verify the executed arm and count spent work, including unsuccessful solves.

    `terminal_no_pose` accepts only the CLI's exit-1 `no_valid_pose` manifest with zero modes."""
    path = run_dir / "dock" / "manifest.json"
    raw = path.read_bytes()
    data = paired_json(raw)
    if not isinstance(data, dict) or not all(isinstance(data.get(k), dict)
                                            for k in ("configuration", "objective", "effort")):
        raise ValueError("incomplete paired search manifest")
    timing = data.get("timing_ms")
    if (not isinstance(timing, dict)
            or not {"grid_build_ms", "search_ms", "write_ms", "total_ms"} <= timing.keys()
            or any(type(v) not in (float, int) or v < 0 for v in timing.values())):
        raise ValueError("invalid paired search timings")
    cap = cfg.fd_steric_comparison_cap
    cooperative = engine == COOPERATIVE_ENGINE
    expected = {
        "seed": seed, "backend": cfg.fd_backend, "optimizer": "opt00",
        "exhaustiveness": cfg.fd_chains, "search_evaluation_budget": cap,
        "mc_steps_per_chain": cfg.fd_steps, "local_max_evaluations": cfg.fd_local_evals,
        "num_modes": cfg.modes, "search_strategy": COOPERATIVE if cooperative else "mc-chains@1",
    }
    if cfg.fd_backend == "cuda":
        expected["search_execution"] = COOPERATIVE if cooperative else "resident-mc"
    else:
        expected["cpu_threads"] = 1
    config = data["configuration"]
    if (data.get("schema_version") != "fd-dock-run-v1"
            or data.get("status") != ("no_valid_pose" if terminal_no_pose else "completed")
            or data["objective"].get("scoring_profile") != "vina"
            or any(type(config.get(k)) is not type(v) or config[k] != v for k, v in expected.items())):
        raise ValueError("unexpected paired search configuration")
    effort = data["effort"]
    used = effort.get("total_evaluations")
    if type(used) is not int or not (0 if terminal_no_pose else 1) <= used <= cap:
        raise ValueError("missing or out-of-budget paired search work")
    if terminal_no_pose and (type(effort.get("num_modes_written")) is not int
                             or effort["num_modes_written"] != 0 or data.get("poses") != []):
        raise ValueError("no_valid_pose manifest wrote modes")
    receipt = data.get("steric_cooperative")
    if cooperative:
        fields = ("initialization_evaluations", "mutation_evaluations", "fresh_restart_evaluations",
                  "checkpoint_promotion_evaluations", "terminal_promotion_evaluations")
        counts = {"evaluation_cap": cap, "joint_evaluations": used, "unused_evaluations": cap - used}
        if (not isinstance(receipt, dict) or receipt.get("policy") != COOPERATIVE
                or type(receipt.get("ranking_lambda")) not in (float, int) or receipt["ranking_lambda"] != 1
                or any(type(receipt.get(k)) is not int or receipt[k] != v for k, v in counts.items())
                or any(type(receipt.get(k)) is not int or receipt[k] < 0 for k in fields)
                or sum(receipt[k] for k in fields) != used):
            raise ValueError("invalid cooperative search receipt")
    elif receipt is not None:
        raise ValueError("unexpected cooperative receipt for independent MC")
    work = {"manifest_sha256": hashlib.sha256(raw).hexdigest(), "effort": effort,
            "timing_ms": timing, "steric_cooperative": receipt}
    if cfg.fd_backend == "cuda":
        work["cuda_execution"] = check_gpu_pair(data, cfg, cooperative)
        work["objective"] = data["objective"]
        work["configuration"] = config
    return work


def run_one(engine, exe, paths, box, template, heavy, reference, permutations, exact, run_dir, seed, cfg):
    run_dir.mkdir()
    row = {"engine": engine, "seed": seed, "argv": [], "artifact_dir": str(run_dir),
           "status": "failed", "exit_code": None}
    begin = time.perf_counter()
    try:
        argv, output = commands(engine, exe, paths, box, run_dir, seed, cfg)
        row["argv"] = argv
        begin = time.perf_counter()
        with (run_dir / "stdout.log").open("wb") as stdout, (run_dir / "stderr.log").open("wb") as stderr:
            result = subprocess.run(argv, cwd=run_dir, stdout=stdout, stderr=stderr,
                                    timeout=cfg.timeout, check=False)
        row["process_wall_seconds"] = time.perf_counter() - begin
        row["exit_code"] = result.returncode
        if result.returncode:
            row["error"] = "nonzero process exit"
            if result.returncode == 1 and getattr(cfg, "fd_steric_comparison_cap", None) is not None:
                try:
                    row.update(paired_work(run_dir, engine, seed, cfg, terminal_no_pose=True))
                except (OSError, ValueError) as exc:
                    row["receipt_error"] = str(exc)
            return row
        if getattr(cfg, "fd_steric_comparison_cap", None) is not None:
            try:
                row.update(paired_work(run_dir, engine, seed, cfg))
            except (OSError, ValueError) as exc:
                row["receipt_error"] = str(exc)
                raise
        if output is None:
            outputs = sorted((run_dir / "unidock").glob("*.pdbqt"))
            if len(outputs) != 1:
                raise ValueError("Uni-Dock latency output is missing or ambiguous")
            output = outputs[0]
        row["metrics"] = evaluate_poses(output, template, heavy, reference, permutations, exact)
        row["output_sha256"] = digest(output)
        row["status"] = "completed"
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        row["error"] = str(exc)
    finally:
        # Always retain elapsed time, including failures/timeouts.
        row["wall_seconds_including_validation"] = time.perf_counter() - begin
    return row


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ferrumdock", required=True)
    p.add_argument("--gnina")
    p.add_argument("--unidock")
    p.add_argument("--out", required=True)
    p.add_argument("--cases", nargs="+", default=["3ptb", "1stp", "1hsg", "10gs"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    p.add_argument("--optimizers", nargs="+", choices=["opt00", "opt01", "opt02", "opt03"])
    p.add_argument("--fd-backend", choices=["cpu", "cuda"])
    p.add_argument("--fd-serial-promotion", action="store_true", default=argparse.SUPPRESS,
                   help="use the scalar hard-promotion control in a paired CUDA comparison")
    p.add_argument("--fd-device-ordinal", type=int,
                   help="assigned visible device index for the paired CUDA resident MC comparison")
    p.add_argument("--fd-chains", type=int)
    p.add_argument("--fd-steps", type=int)
    p.add_argument("--fd-steric-comparison-cap", type=int, metavar="N",
                   help="pair independent MC and steric-cooperative-v1 at the same evaluation cap "
                        "(Vina opt00, 16 walkers, CPU by default, N >= 37)")
    p.add_argument("--fd-local-evals", type=int, default=128)
    p.add_argument("--gnina-cpu", type=int, default=8)
    p.add_argument("--gnina-exhaustiveness", type=int, default=8)
    p.add_argument("--unidock-mode", choices=["fast", "balance", "detail"], default="balance")
    p.add_argument("--modes", type=int, default=9)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--timeout", type=int, default=600)
    cfg = p.parse_args(argv)
    cap = cfg.fd_steric_comparison_cap
    device = cfg.fd_device_ordinal
    if device is None:
        if getattr(cfg, "fd_serial_promotion", False):
            p.error("--fd-serial-promotion requires a paired CUDA run and --fd-device-ordinal")
        del cfg.fd_device_ordinal  # Preserve unpaired and CPU report settings.
    elif cap is None or cfg.fd_backend != "cuda" or not 0 <= device < 2**31:
        p.error("--fd-device-ordinal needs a paired CUDA run and a valid device index")
    if cap is not None:
        if cfg.fd_backend == "cuda" and (device is None or cap >= 2**32 - 1):
            p.error("paired CUDA requires --fd-device-ordinal and a cap below 4294967295")
        if (cap < 37 or cfg.fd_chains not in (None, 16)
                or cfg.optimizers not in (None, ["opt00"]) or cfg.fd_steps is not None
                or cfg.gnina or cfg.unidock):
            p.error("steric comparison requires N >= 37, opt00, 16 chains, no external engines or step override")
        # Use the v1 proposal ceiling. Realized work comes from the receipt.
        cfg.fd_steps = (cap + 15) // 16
        # The independent resident arm reserves four random initialization attempts.
        if cfg.fd_backend == "cuda" and (cfg.fd_steps + 4) * cfg.fd_local_evals > 2**32 - 1:
            p.error("paired CUDA exceeds the resident MC per-chain evaluation limit")
        cfg.fd_backend, cfg.fd_chains, cfg.optimizers = cfg.fd_backend or "cpu", 16, ["opt00"]
    else:
        cfg.fd_steps = 16 if cfg.fd_steps is None else cfg.fd_steps
        cfg.fd_chains = 8 if cfg.fd_chains is None else cfg.fd_chains
        cfg.fd_backend = cfg.fd_backend or "cuda"
        cfg.optimizers = cfg.optimizers or ["opt00", "opt01"]
    for values in (cfg.cases, cfg.seeds, cfg.optimizers):
        if len(set(values)) != len(values):
            p.error("duplicate case, seed or optimizer")
    if any(not 1 <= seed <= 2147483647 for seed in cfg.seeds):
        p.error("seeds must be positive signed 32-bit integers")
    if min(cfg.fd_chains, cfg.fd_steps, cfg.fd_local_evals, cfg.gnina_cpu,
           cfg.gnina_exhaustiveness, cfg.modes, cfg.repeats, cfg.timeout) < 1:
        p.error("budgets and repeat counts must be positive")
    if any(not case.isalnum() for case in cfg.cases):
        p.error("case IDs must be alphanumeric fixture directory names")
    return cfg


def main():
    cfg = parse_args()
    paired = cfg.fd_steric_comparison_cap is not None
    out = Path(cfg.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    engines = {f"fd-{opt}": executable(cfg.ferrumdock) for opt in cfg.optimizers}
    if paired:
        engines[COOPERATIVE_ENGINE] = engines["fd-opt00"]
    for name in ("gnina", "unidock"):
        if getattr(cfg, name):
            engines[name] = executable(getattr(cfg, name))
    if paired:
        # Identify only the assigned visible device from the completed launch.
        gpu_info = ({"skipped": "CPU-only paired run"} if cfg.fd_backend == "cpu" else
                    {"source": "cuda_execution in each paired manifest"})
    else:
        gpu_info = probe(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"])
    report = {"schema": "fd-engine-latency-v1", "scope": "prepared single-complex latency; not screening throughput",
              "settings": {k: v for k, v in vars(cfg).items() if paired or k != "fd_steric_comparison_cap"},
              "environment": {"platform": platform.platform(),
              "cpu_count": os.cpu_count(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "gpu": gpu_info},
              "engines": {name: {"path": exe, "sha256": digest(exe), "version": probe([exe, "--version"])}
                          for name, exe in engines.items()}, "cases": {}, "runs": []}
    report_path = out / "report.json"
    atomic_json(report_path, report)
    pair_index = 0
    panel_device = None
    for case in cfg.cases:
        paths, box, template, heavy, reference = load_case(FIXTURES / case)
        permutations, exact = graph_permutations(paths["ligand_manifest"], template, heavy)
        report["cases"][case] = {name: digest(path) for name, path in paths.items()}
        for seed, repeat in itertools.product(cfg.seeds, range(cfg.repeats)):
            # Alternate across target boundaries, including odd-sized seed sets.
            order = reversed(engines) if paired and pair_index % 2 else engines
            pair_index += 1
            for engine in order:
                exe = engines[engine]
                run_dir = out / f"{case}-{seed}-{repeat}-{engine}"
                row = run_one(engine, exe, paths, box, template, heavy, reference,
                              permutations, exact, run_dir, seed, cfg)
                row.update(case=case, repeat=repeat)
                if paired and cfg.fd_backend == "cuda":
                    panel_device = check_panel_device(row, panel_device)
                report["runs"].append(row)
                atomic_json(report_path, report)
    counts = Counter(row["status"] for row in report["runs"])
    print(json.dumps({"runs": len(report["runs"]), "counts": counts, "report": str(report_path)}))
    return int(counts["failed"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
