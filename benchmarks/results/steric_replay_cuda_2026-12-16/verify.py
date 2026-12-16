"""Check complete 1mtv/44 counted CUDA replays, then localize the first change."""
import hashlib
import json
import math
from pathlib import Path
import re
import sys

INPUTS = {
    "receptor": "6eb2994ae043aa68a409d3c0586ed2fca5b608985556abf5ae57e443c60fffd0",
    "ligand": "fa69cfb76db022d38ff4e3c94c5283e7d604919ea6c357a39c4247cb9a5793d9",
}
SETTINGS = dict(seed=44, backend="cuda", search_execution="resident-mc",
                optimizer="opt00", exhaustiveness=16, mc_steps_per_chain=2048,
                local_max_evaluations=128, num_modes=9, search_evaluation_budget=32768,
                search_strategy="mc-chains@1", cuda_mapping="warp-per-chain",
                cuda_kernels="rust", rng_policy="pcg32-device-splitmix-v1",
                rmsd_cutoff_angstrom=2.0, mc_temperature_kcal_mol=1.2)
TRACE_SHA256 = {
    "lattice": "5a504fb9c84041aab7f12494258c209c9b0afcf59eadb82fa9663fb5849a63b6",
    "projected": "85e0c05316909943f9972bacb9245b631d81a2884ee4aa81ac8536f141021744",
}
COUNTERS = ("evaluations", "iterations", "attempted", "accepted", "rejected_mc",
            "failed_local", "truncated_local", "infeasible", "proposal_index")
FLAGS = ("initialized", "has_best", "best_feasible", "exhausted")
FIELDS = {*COUNTERS, *FLAGS, "version", "seed", "chain", "round", "steps",
          "best_step", "remaining", "rng_state", "rng_inc", "pose_energy_sha256"}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def parse_record(data):
    def unique(items):
        require(len(items) == len(dict(items)), "duplicate receipt key")
        return dict(items)

    def finite(token):
        value = float(token)
        require(math.isfinite(value), "nonfinite number")
        return value

    return json.loads(data, object_pairs_hook=unique, parse_float=finite, parse_constant=finite)


def initial_failures(row):
    # A completed proposal is accepted, Metropolis-rejected or a local failure.
    # Other failures occurred while obtaining the initial state.
    return row["failed_local"] - (row["attempted"] - row["accepted"] - row["rejected_mc"])


def read_trace(lines, effort):
    """Validate the 16 equal slot quotas and reconcile trace counters with the run."""
    require(all(type(v) is int and v >= 0 for v in effort.values()), "invalid effort count")
    rows = []
    for line in lines:
        if not line.startswith("FD_RESIDENT_MC_WORK"):
            continue
        tag, data = line.split("\t", 1)
        row = parse_record(data)
        index, chain = divmod(len(rows), 16)
        where = f"round {index} chain {chain}"
        require(tag == "FD_RESIDENT_MC_WORK" and set(row) == FIELDS, where)
        for key, value in row.items():
            if key in ("rng_inc", "rng_state", "pose_energy_sha256"):
                width = 64 if key == "pose_energy_sha256" else 16
                require(isinstance(value, str) and len(value) == width
                        and re.fullmatch("[0-9a-f]+", value), f"{where} {key}")
            else:
                require(type(value) is int and 0 <= value <= 0xffffffff, f"{where} {key}")
        require((row["version"], row["seed"], row["round"], row["chain"])
                == (1, 44, index, chain), f"out of order at {where}")
        require(all(row[k] in (0, 1) for k in FLAGS) and row["initialized"] == 1
                and row["remaining"] + row["evaluations"] == 2048
                and bool(row["exhausted"]) == (row["remaining"] == 0)
                and row["proposal_index"] == row["attempted"]
                and row["accepted"] + row["rejected_mc"] <= row["attempted"]
                and row["best_step"] <= row["proposal_index"]
                and int(row["rng_inc"], 16) % 2, f"inconsistent counters at {where}")
        prev = rows[-16] if index else None
        failures = initial_failures(row)
        require(0 <= failures < 4 and (not prev or failures == initial_failures(prev)),
                f"inconsistent initialization at {where}")
        require(row["steps"] > 0 and (not chain or rows[-1]["steps"] == row["steps"])
                and row["attempted"] - (prev["attempted"] if prev else 0) <= row["steps"],
                f"invalid interval at {where}")
        if prev:
            require(row["rng_inc"] == prev["rng_inc"]
                    and all(row[k] >= prev[k] for k in COUNTERS), f"regression at {where}")
        rows.append(row)
    require(rows and len(rows) % 16 == 0 and all(r["exhausted"] for r in rows[-16:]),
            "incomplete trace")
    require(len(rows) == 16 or not all(r["exhausted"] for r in rows[-32:-16]),
            "extra interval after exhaustion")
    for name, field in (("mc_proposals_completed", "attempted"),
                        ("total_evaluations", "evaluations"),
                        ("truncated_local_solves", "truncated_local"),
                        ("failed_local_solves", "failed_local")):
        require(sum(r[field] for r in rows[-16:]) == effort[name], f"effort mismatch {name}")
    solves = sum(1 + initial_failures(r) + r["attempted"] for r in rows[-16:])
    require(solves == effort["total_local_solves"] == sum(
        effort[k + "_local_solves"] for k in ("failed", "truncated", "converged")
    ), "local solve totals")
    feasible = solves - effort["failed_local_solves"] - sum(r["infeasible"] for r in rows[-16:])
    require(effort.get("energy_only_evaluations") == 0
            and effort.get("feasible_candidates_observed") == feasible,
            "feasible candidate count or unaccounted evaluations")
    return rows


def first_difference(a, b):
    for x, y in zip(a, b):
        if x != y:
            return dict(round=x["round"], chain=x["chain"],
                        changes={k: [x[k], y[k]] for k in sorted(x) if x[k] != y[k]})
    if len(a) != len(b):
        return dict(missing_after=min(len(a), len(b)))
    return None


def score_difference(left, right):
    """Localize output drift even when both receipts and all counters agree."""
    a, b = left.splitlines(), right.splitlines()
    if not a or not b or a[0] != b[0]:
        return "missing or changed score header"
    keys = a[0].split(b"\t")
    if keys[:4] != [b"rank", b"candidate_id", b"chain_id", b"proposal_index"]:
        return "unknown score header"
    for rank, (x, y) in enumerate(zip(a[1:], b[1:]), 1):
        if x == y:
            continue
        u, v = x.split(b"\t"), y.split(b"\t")
        if len(u) != len(keys) or len(v) != len(keys) or u[0] != v[0] or u[0] != str(rank).encode():
            return f"score row {rank} changed shape or rank"
        changed = [key for key, old, new in zip(keys, u, v) if old != new]
        return f"rank {rank}, fields {changed!r}"
    return "score row count changed" if len(a) != len(b) else "score line endings changed"


def verify_triplet(root):
    """control has no diagnostics, first and second must replay every observed chain."""
    runs = []
    traces = []
    scores = []
    for lane in ("control", "first", "second"):
        base = root / lane
        receipt = parse_record((base / "manifest.json").read_bytes())
        config, obj = receipt["configuration"], receipt["objective"]
        require(receipt["status"] == "completed" and type(receipt["exit_code"]) is int
                and receipt["exit_code"] == 0
                and SETTINGS.items() <= config.items() and obj["scoring_profile"] == "vina"
                and obj["grid_spacing_angstrom"] == 0.375, f"unexpected run {lane}")
        require(receipt["box"]["center_angstrom"] == [40.301, 22.687, 55.0105]
                and receipt["box"]["size_angstrom"] == [20.162, 20., 20.]
                and receipt["box"]["penalty_stiffness"] == 1000., "unexpected search box")
        for key, digest in INPUTS.items():
            require(receipt["inputs"][key]["fdmol_sha256"] == digest, f"wrong input {key}")
        artifacts = {}
        for name in ("poses.pdbqt", "poses.sdf", "scores.tsv"):
            data = (base / name).read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            entries = [s for s in receipt["artifacts"] if s["name"] == name]
            require(len(entries) == 1 and type(entries[0]["bytes"]) is int
                    and entries[0]["sha256"] == digest
                    and entries[0]["bytes"] == len(data) > 0, f"artifact mismatch {name}")
            artifacts[name] = digest
            if name == "scores.tsv":
                scores.append(data)
        gpu = receipt["cuda_execution"]
        device = {k: gpu[k] for k in ("device_name", "compute_capability", "driver_version",
                                       "device_ordinal", "ptx_sha256", "launch_interface")}
        exe = receipt["build"]["executable_sha256"]
        require(all(isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s)
                    for s in (exe, device["ptx_sha256"], config["config_sha256"])),
                "missing binary, PTX or configuration identity")
        runs.append(dict(executable=exe, device=device, settings=config, box=receipt["box"],
                         objective=obj, effort=receipt["effort"], artifacts=artifacts))
        with (root / (lane + ".stderr")).open() as stream:
            if lane == "control":
                require(not any(s.startswith("FD_RESIDENT_MC_WORK") for s in stream),
                        "control was traced")
            else:
                traces.append(read_trace(stream, receipt["effort"]))
    diff = first_difference(*traces)
    require(diff is None, f"within-arm replay mismatch {diff}")
    for i, lane in enumerate(("first", "second"), 1):
        changed = [key for key in runs[0] if runs[0][key] != runs[i][key]]
        if changed:
            files = [k for k, v in runs[0]["artifacts"].items() if runs[i]["artifacts"][k] != v]
            detail = score_difference(scores[0], scores[i]) if "scores.tsv" in files else ""
            raise ValueError(f"control vs {lane} mismatch {changed} {files} {detail}".rstrip())
    return runs[0], traces[0]


def summarize(left, a, right, b):
    for arm in (left, right):
        effort = arm["effort"]
        require(effort["chains_requested"] == effort["chains_completed"] == 16
                and effort["mc_proposals_requested"] == 32768
                and effort["num_modes_requested"] == effort["num_modes_written"] == 9,
                "partial chain or output count")
        require(SETTINGS.items() <= arm["settings"].items(), "unexpected settings")
    require([x["rng_inc"] for x in a[:16]] == [x["rng_inc"] for x in b[:16]],
            "RNG stream changed between arms")
    for field in ("executable", "box", "device"):
        require(left[field] == right[field], f"mismatched {field}")
    lc, rc = (dict(r["settings"]) for r in (left, right))
    require(lc.pop("config_sha256") != rc.pop("config_sha256") and lc == rc,
            "control confounded or identity reused")
    require(dict(left["objective"], steric_control="projected-mc",
                 grid_projection="search-box-v1") == right["objective"]
            and not {"steric_control", "grid_projection"}.intersection(left["objective"]),
            "wrong projection arms")
    return dict(lattice=left, projected=right, first_difference=first_difference(a, b),
                first_chunk_initial_failures=[[initial_failures(x) for x in t[:16]] for t in (a, b)],
                first_chunk_different_chains=[i for i in range(16) if a[i] != b[i]],
                observed_rounds=[len(a) // 16, len(b) // 16])


def compare(lattice, projected):
    return summarize(*verify_triplet(lattice), *verify_triplet(projected))


def check_archive():
    """Replay counter arithmetic. Artifact verification still requires fresh run directories."""
    root = Path(__file__).parent
    saved = parse_record((root / "comparison.json").read_bytes())
    traces = []
    for name, expected in TRACE_SHA256.items():
        data = (root / (name + ".jsonl")).read_bytes()
        require(hashlib.sha256(data).hexdigest() == expected, f"changed {name} trace")
        lines = ("FD_RESIDENT_MC_WORK\t" + s for s in data.decode().splitlines())
        traces.append(read_trace(lines, saved[name]["effort"]))
    result = summarize(saved["lattice"], traces[0], saved["projected"], traces[1])
    require(result == saved, "published counters or first difference do not match")
    return result


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        print("verified counter traces", check_archive()["observed_rounds"])
    elif len(sys.argv) == 3:
        print(json.dumps(compare(Path(sys.argv[1]), Path(sys.argv[2])), indent=2, sort_keys=True))
    else:
        sys.exit("usage: verify.py check | LATTICE_DIR PROJECTED_DIR")
