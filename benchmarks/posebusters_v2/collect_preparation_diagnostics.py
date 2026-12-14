#!/usr/bin/env python3
"""Collect independent PoseBusters v2 native preparation-stage diagnostics.

Benchmark-only, local evidence. For every frozen source row it runs three
stages that do not depend on one another (the joined prepare-complex-native
run stops at its first failure): raw reference/start identity, the native
`prepare-ligand-native` SDF policy, and the native `prepare-receptor-native`
PDB policy. The options come from the joined manifest's recorded policy through
`prepare_posebusters_v2.native_policy_args`, so they match the ordinary
preparation. Output is the `fd-pb2-stage-diagnostics-v1` input of
`audit_preparation.py`; joined decisions are copied, never changed. No docking,
download, dataset or cache write, and no product dependency.
"""
from __future__ import annotations

import argparse
import json
import errno
import math
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import audit_preparation as audit  # noqa: E402
import prepare_posebusters_v2 as PREP  # noqa: E402

SOURCE_SCHEMA = "fd-posebusters-v2-source-v1"
HETERO_METHOD = "any-hetatm-atom-inside-reference-box-v1"
REASON_MAX = 240
DEFAULT_TIMEOUT = 60
MAX_TIMEOUT = 600
HELP_TIMEOUT = 60
PATH_RE = re.compile(r"(?<![\w.])/[^\s'\"`,;:)\]]+")
SUBCOMMAND = {"ligand": "prepare-ligand-native", "receptor": "prepare-receptor-native"}
OUTPUTS = {"ligand": ("ligand.pdbqt", "ligand.fdmol"),
           "receptor": ("receptor.pdbqt", "receptor.fdmol")}
IDENTITY_MISMATCH = "reference vs start_conf identity mismatch"
# Constant per-role names keep source members and host names out of every
# subprocess input and out of native/RDKit diagnostics.
ROLE_FILE = {"receptor": "receptor.pdb", "reference": "reference.sdf", "start": "start.sdf"}


# The native CLI maps every CliError::usage to exit 2 and prints a plain message.
USAGE_EXIT = 2
MIN_KNOWN_PATH = 4


def known_path_strings(known):
    """Absolute, normalized path strings safe to redact as whole paths.

    Relative entries are made absolute; the bare placeholder, ".", "..", the
    root and generic short strings are dropped so they cannot rewrite numbers
    or prose. A real path that contains marker text is kept.
    """
    out = set()
    for k in known:
        s = str(k)
        if not s.strip() or s in {".", "..", "/", "<path>"}:
            continue
        for cand in ((s, os.path.normpath(s)) if os.path.isabs(s) else (os.path.abspath(s),)):
            if cand != "/" and len(cand) >= MIN_KNOWN_PATH and os.path.isabs(cand):
                out.add(cand)
    return sorted(out, key=len, reverse=True)


SURROGATE_RE = re.compile("[\ud800-\udfff]")
RAW_BYTE_RE = re.compile("[\udc80-\udcff]")  # surrogateescape stand-ins for raw bytes
NON_RAW_SURROGATE_RE = re.compile("[\ud800-\udc7f\udd00-\udfff]")


def _escaped(text):
    """Backslash, quote and common control escapes, as Rust Debug prints them."""
    return (text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
            .replace("\r", "\\r").replace("\t", "\\t"))


def _spellings(path):
    """Raw, lossy, escaped (Rust Debug / Python repr / JSON) and collapsed forms.

    The product is bounded: whitespace {as is, collapsed} x rendering. Rust
    Path::display() spells invalid UTF-8 as U+FFFD and Path Debug as \\xHH; hex
    escapes are inserted after the other escapes so they are not re-escaped.
    """
    forms = set()
    for text in (path, " ".join(path.split())):
        lossy = _lossy(text)
        forms.update((text, lossy, repr(text)[1:-1], json.dumps(text)[1:-1],
                      json.dumps(lossy)[1:-1], _escaped(text), _escaped(lossy)))
        forms.update(RAW_BYTE_RE.sub(lambda m, f=fmt: f % (ord(m.group()) - 0xDC00),
                                     _escaped(text)) for fmt in ("\\x%02X", "\\x%02x"))
    return forms


def _lossy(text):
    """Text with raw-byte escapes and every stray surrogate replaced by U+FFFD."""
    try:
        text = text.encode("utf-8", "surrogateescape").decode("utf-8", "replace")
    except UnicodeEncodeError:  # a high or other unpaired surrogate is not a raw byte
        pass
    return SURROGATE_RE.sub("\ufffd", text)


def _utf8(text):
    """UTF-8 bytes with raw-byte escapes restored; any other surrogate as U+FFFD."""
    return NON_RAW_SURROGATE_RE.sub("\ufffd", text).encode("utf-8", "surrogateescape")


def _byte_spellings(path):
    """Spellings of a known path as the native child can emit them, as bytes.

    Raw candidates are os.fsencode(path), the real filesystem bytes whatever
    charset this process decodes names with, and the UTF-8 bytes of the text,
    so a literal Unicode path is still matched under an ASCII filesystem charset.
    """
    raws = {_utf8(path)}
    try:
        raws.add(os.fsencode(path))
    except UnicodeEncodeError:
        pass
    forms = set(raws)
    for raw in raws:
        forms.update(_utf8(f) for f in _spellings(raw.decode("utf-8", "surrogateescape")))
    return forms


def _pattern(forms):
    """Whole-path pattern over str or bytes forms (all of one type)."""
    sample = next(iter(forms))
    pre, post, bar = ((b"(?<![\\w.])", b"(?![\\w-])", b"|") if isinstance(sample, bytes)
                      else (r"(?<![\w.])", r"(?![\w-])", "|"))
    alt = bar.join(re.escape(f) for f in sorted(forms, key=len, reverse=True))
    return re.compile(pre + (b"(?:" if isinstance(sample, bytes) else "(?:") + alt
                      + (b")" if isinstance(sample, bytes) else ")") + post)


def redact_known(text, known=()):
    """Replace every known whole path, in all spellings, in one pass over str text."""
    forms = {f for p in known_path_strings(known) for f in _spellings(p) if f}
    if forms:
        text = _pattern(forms).sub("<path>", text)
    return _lossy(text)


def redact_stream(data, known=()):
    """Child output bytes with whole known paths replaced, then decoded safely.

    Matching happens on the raw bytes, before any decoding, newline
    translation or line cut, so it cannot depend on this process's filesystem
    charset. Only the already-redacted remainder is decoded (invalid bytes ->
    U+FFFD).
    """
    if isinstance(data, str):
        data = _utf8(data)
    forms = {f for p in known_path_strings(known) for f in _byte_spellings(p) if f}
    if forms:
        data = _pattern(forms).sub(b"<path>", data)
    return data.decode("utf-8", "replace")


def scrub(text, limit=REASON_MAX, known=()):
    """One bounded line without host paths.

    Known host/input/work paths are redacted whole, in one pass over the full
    text, before whitespace collapsing, line selection or truncation; then any
    remaining absolute-path token.
    """
    text = " ".join(redact_known(str(text), known).split())
    text = PATH_RE.sub("<path>", text)
    return text[:limit] or "unspecified"


def decode_stream(data):
    """Help-probe output as text; invalid bytes become U+FFFD."""
    return data if isinstance(data, str) else (data or b"").decode("utf-8", "replace")


def known_path_tuple(*paths):
    return tuple(p for q in paths for p in (q, q.resolve(), q.parent, q.resolve().parent))


def _reason(exc, known=()):
    if isinstance(exc, OSError):
        code = errno.errorcode.get(exc.errno) if isinstance(exc.errno, int) else None
        msg = f"{type(exc).__name__}: {code}" if code else type(exc).__name__
    else:
        msg = scrub(exc, known=known)
    if msg.startswith(IDENTITY_MISMATCH):
        msg = IDENTITY_MISMATCH  # the suffix would carry source-derived SMILES
    stage = getattr(exc, "failure_stage", None)
    return f"{stage}: {msg}" if isinstance(stage, str) else msg


def _cell(status, reason=None):
    return {"status": status} if reason is None else {"status": status, "reason": reason}


def verify_inputs(src, joined, source_path, archive_path, joined_path, binary_path):
    """Verify every pin and return (policy, joined rows by id, digests)."""
    if src.get("schema") != SOURCE_SCHEMA or not isinstance(src.get("targets"), list):
        raise ValueError(f"expected source manifest schema {SOURCE_SCHEMA}")
    if joined.get("schema") != PREP.SCHEMA or not isinstance(joined.get("targets"), list):
        raise ValueError(f"expected joined manifest schema {PREP.SCHEMA}")
    if joined.get("prep_arm") != "rust_native":
        raise ValueError("joined manifest is not the rust_native preparation arm")
    archive_sha = (src.get("archive") or {}).get("sha256")
    digests = {
        "source_manifest_sha256": audit.sha256_file(source_path),
        "joint_prep_manifest_sha256": audit.sha256_file(joined_path),
        "binary_sha256": audit.sha256_file(binary_path),
    }
    if not isinstance(archive_sha, str) or not audit.SHA_RE.fullmatch(archive_sha):
        raise ValueError("source manifest lacks a valid archive sha256")
    if audit.sha256_file(archive_path) != archive_sha:
        raise ValueError("archive digest does not match the source manifest pin")
    if joined.get("source_manifest_sha256") != digests["source_manifest_sha256"]:
        raise ValueError("joined manifest was not prepared from this source manifest")
    if joined.get("ferrumdock_bin_sha256") != digests["binary_sha256"]:
        raise ValueError("executable digest does not match the joined manifest")

    recorded = joined.get("native_preparation_policy")
    if not isinstance(recorded, dict):
        raise ValueError("joined manifest lacks native_preparation_policy")
    policy = PREP.resolve_native_policy(
        True,
        infer_disulfides=recorded.get("disulfides") == "infer",
        omit_incomplete_outside_box=bool(recorded.get("omit_incomplete_outside_box")),
        allow_fixed_zinc=recorded.get("hetero") == "fixed-zinc-pdb",
        allow_fixed_divalent_ions=recorded.get("hetero") == "fixed-divalent-pdb",
        observed_v2000_carbon_stereo="ligand_stereo" in recorded,
        observed_v2000_phosphorus_stereo="ligand_phosphorus_stereo" in recorded,
        retain_edo_gol="solvent" in recorded,
        retain_sulfate="sulfate" in recorded,
        retain_dms="dms" in recorded,
        model_gol_oh="gol_oh" in recorded,
        retain_peg="peg" in recorded,
    )
    if {k: v for k, v in recorded.items() if k != "cli_preflight"} != policy:
        raise ValueError("recorded native policy is not a resolvable policy")

    src_ids = [r.get("target_id") if isinstance(r, dict) else None for r in src["targets"]]
    joined_ids = [r.get("target_id") if isinstance(r, dict) else None for r in joined["targets"]]
    for name, ids in (("source", src_ids), ("joined", joined_ids)):
        if any(not isinstance(t, str) or not t for t in ids) or len(set(ids)) != len(ids):
            raise ValueError(f"{name} manifest has malformed or duplicate target ids")
    if src_ids != joined_ids:
        raise ValueError("joined target ids do not match the source manifest in order")
    for s, j in zip(src["targets"], joined["targets"]):
        status = j.get("prep_status")
        if status not in audit.JOINED_STATUSES:
            raise ValueError(f"{j['target_id']}: invalid joined prep_status")
        if (status == "missing_source") != (s.get("source_status") != "indexed"):
            raise ValueError(f"{j['target_id']}: joined status contradicts source status")
        stage = j.get("failure_stage")
        if stage is not None and not isinstance(stage, str):
            raise ValueError(f"{j['target_id']}: joined failure_stage must be a string")
    return policy, digests


def hetero_groups(pdb_text, box):
    """Candidate HETATM groups per residue name by the named geometric method.

    A group is in_shell when any of its atoms lies inside the closed reference
    box (no extra padding), outside_shell otherwise, and unknown_box when the
    box or an atom coordinate is unavailable. Observation only.
    """
    groups = {}
    for line in pdb_text.splitlines():
        if not line.startswith("HETATM"):
            continue
        key = (line[17:20].strip().upper(), line[21:22], line[22:26].strip(), line[26:27])
        try:
            xyz = tuple(float(line[a:b]) for a, b in ((30, 38), (38, 46), (46, 54)))
            if not all(math.isfinite(v) for v in xyz):
                xyz = None
        except ValueError:
            xyz = None
        groups.setdefault(key, []).append(xyz)
    out = {}
    for (code, *_), atoms in sorted(groups.items()):
        entry = out.setdefault(code or "UNK", {
            "groups": 0, "in_shell": 0, "outside_shell": 0, "unknown_box": 0})
        entry["groups"] += 1
        if box is None or any(a is None for a in atoms):
            entry["unknown_box"] += 1
        elif any(all(abs(v - c) <= s / 2.0 for v, c, s in zip(a, box["center"], box["size"]))
                 for a in atoms):
            entry["in_shell"] += 1
        else:
            entry["outside_shell"] += 1
    return out


def _switch_gaps(binary, policy, timeout):
    """Per side: CLI not runnable, missing policy switches in the help, or a help failure.

    The help probe always runs so a non-runnable executable is blocked, never
    reported as a native preparation failure.
    """
    gaps = {}
    for side, sub in SUBCOMMAND.items():
        needed = [t for owner, toks in PREP.native_policy_args(policy) if owner == side
                  for t in toks if t.startswith("--")]
        if side == "receptor" and policy["omit_incomplete_outside_box"]:
            needed.append("--omit-incomplete-outside-box")
        try:
            res = subprocess.run([str(binary), sub, "--help"], capture_output=True,
                                 timeout=timeout)
        except (subprocess.TimeoutExpired, OSError) as exc:
            gaps[side] = f"{sub} --help failed: {type(exc).__name__}"
            continue
        text = decode_stream(res.stdout) + decode_stream(res.stderr)
        missing = [f for f in needed if not PREP.help_has_switch(text, f)]
        if res.returncode != 0:
            gaps[side] = f"{sub} --help failed"
        elif missing:
            gaps[side] = f"{sub} lacks switch(es) {', '.join(missing)}"
    return gaps


def _cli_gap(gap):
    kind = "cli_unrunnable" if "--help failed" in gap else "cli_switch_unsupported"
    return f"{kind}: {gap}"


def _run_stage(side, cmd, out_dir, timeout, known=(), cwd=None):
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=timeout, cwd=cwd)
    except subprocess.TimeoutExpired:
        return _cell("timeout", f"{SUBCOMMAND[side]} exceeded {timeout}s")
    except OSError as exc:
        return _cell("blocked", f"cli_unrunnable: {SUBCOMMAND[side]}: {type(exc).__name__}")
    if res.returncode != 0:
        # Redact the full untranslated stream before any strip, split or line cut;
        # whitespace-only stderr falls back to stdout.
        err = res.stderr or b""
        raw = redact_stream(err if err.strip() else res.stdout or b"", known).strip()
        text = " ".join(raw.splitlines()[:3])
        if res.returncode in (126, 127) or res.returncode < 0:
            return _cell("blocked", f"cli_unrunnable: {SUBCOMMAND[side]} exit {res.returncode}")
        if res.returncode == USAGE_EXIT:
            return _cell("blocked", f"cli_usage: {scrub(text, known=known)}")
        return _cell("fail", scrub(text or f"{SUBCOMMAND[side]} failed", known=known))
    base = Path(cwd) / out_dir if cwd is not None else Path(out_dir)
    absent = [n for n in OUTPUTS[side] if not (base / n).is_file()]
    if absent:
        return _cell("fail", f"{SUBCOMMAND[side]} succeeded without {', '.join(absent)}")
    return _cell("pass")


def _extract_roles(archive, files, root, known=()):
    paths, gaps = {}, {}
    for role in ("receptor", "reference", "start"):
        info = files.get(role) if isinstance(files, dict) else None
        if not info:
            gaps[role] = "indexed source role absent"
            continue
        try:
            dst = root / role / ROLE_FILE[role]
            PREP._safe_extract_member(archive, info, dst)
            paths[role] = dst
        except Exception as exc:  # noqa: BLE001 - every cause is recorded
            gaps[role] = _reason(exc, known)
    return paths, gaps


def _blocked_by(gaps, roles):
    return "; ".join(f"source_extraction: {r}: {gaps[r]}" for r in roles if r in gaps)


def diagnose_target(src_row, joined_row, archive, binary, policy, gaps_cli, timeout, work,
                    known=()):
    tid = src_row["target_id"]
    known = (*known, work, work.resolve(), binary)
    paths, gaps = _extract_roles(archive, src_row.get("files"), work / "raw", known)
    mols, errors = {}, {}
    for role in ("reference", "start"):
        if role in paths:
            try:
                mols[role] = PREP._parse_single_sdf(paths[role], role)
            except Exception as exc:  # noqa: BLE001
                errors[role] = _reason(exc, known)

    # identity: raw reference/start atom identity
    if gaps.keys() & {"reference", "start"}:
        identity = _cell("blocked", _blocked_by(gaps, ("reference", "start")))
    elif errors:
        identity = _cell("fail", "; ".join(f"{r}: {errors[r]}" for r in ("reference", "start")
                                           if r in errors))
    else:
        try:
            PREP._match_start_to_ref_heavy(mols["start"], mols["reference"])
            identity = _cell("pass")
        except Exception as exc:  # noqa: BLE001
            identity = _cell("fail", _reason(exc, known))

    # reference box: needed only by the box-scoped receptor policy and hetero shells
    box, box_why = None, None
    if "reference" in gaps:
        box_why = _blocked_by(gaps, ("reference",))
    elif "reference" in errors:
        box_why = f"reference: {errors['reference']}"
    else:
        try:
            box = PREP.reference_heavy_box(mols["reference"])
        except Exception as exc:  # noqa: BLE001
            box_why = f"reference: {_reason(exc, known)}"

    def rel(path):
        return Path(path).relative_to(work).as_posix()

    if "start" in gaps:
        ligand = _cell("blocked", _blocked_by(gaps, ("start",)))
    elif "ligand" in gaps_cli:
        ligand = _cell("blocked", _cli_gap(gaps_cli['ligand']))
    else:
        out_dir = Path("stages") / "ligand"
        cmd = [str(binary), SUBCOMMAND["ligand"], "--sdf", rel(paths["start"]),
               "--hydrogens", "keep", "--scoring", "vina", "--out-dir", out_dir.as_posix()]
        for owner, tokens in PREP.native_policy_args(policy):
            if owner == "ligand":
                cmd.extend(tokens)
        ligand = _run_stage("ligand", cmd, out_dir, timeout, known, cwd=work)

    if "receptor" in gaps:
        receptor = _cell("blocked", _blocked_by(gaps, ("receptor",)))
    elif policy["omit_incomplete_outside_box"] and box is None:
        receptor = _cell("blocked", f"reference_box_unavailable: {box_why}")
    elif "receptor" in gaps_cli:
        receptor = _cell("blocked", _cli_gap(gaps_cli['receptor']))
    else:
        out_dir = Path("stages") / "receptor"
        cmd = [str(binary), SUBCOMMAND["receptor"], "--pdb", rel(paths["receptor"]),
               "--termini", policy["termini"], "--scoring", "vina", "--out-dir", out_dir.as_posix()]
        for owner, tokens in PREP.native_policy_args(policy):
            if owner == "receptor":
                cmd.extend(tokens)
        if policy["omit_incomplete_outside_box"]:
            box_path = work / "omit_box.json"
            PREP.write_omission_box(box_path, box)
            cmd.extend(["--omit-incomplete-outside-box", rel(box_path)])
        receptor = _run_stage("receptor", cmd, out_dir, timeout, known, cwd=work)

    hetero = {}
    if "receptor" in paths:
        hetero = hetero_groups(
            paths["receptor"].read_bytes().decode("utf-8", errors="replace"), box)
    status = joined_row["prep_status"]
    return {
        "target_id": tid, "identity": identity, "ligand": ligand, "receptor": receptor,
        "joined_status": status,
        "joined_stage": None if status == "prepared" else joined_row.get("failure_stage"),
        "hetero": hetero,
    }


def collect(source_path, archive_path, joined_path, binary_path, out_path,
            stage_timeout=DEFAULT_TIMEOUT):
    if not 0 < stage_timeout <= MAX_TIMEOUT:
        raise ValueError(f"stage timeout must be in (0, {MAX_TIMEOUT}] seconds")
    source_path, archive_path = Path(source_path), Path(archive_path)
    joined_path, binary_path, out_path = Path(joined_path), Path(binary_path), Path(out_path)
    if out_path.exists():
        raise FileExistsError("output path already exists")
    src = json.loads(source_path.read_text(encoding="utf-8"))
    joined = json.loads(joined_path.read_text(encoding="utf-8"))
    policy, digests = verify_inputs(src, joined, source_path, archive_path, joined_path,
                                    binary_path)
    PREP.pi.load_backend()
    gaps_cli = _switch_gaps(binary_path.resolve(), policy, HELP_TIMEOUT)
    rows = []
    known_paths = known_path_tuple(source_path, archive_path, joined_path, binary_path, out_path)
    with zipfile.ZipFile(archive_path) as archive:
        for src_row, joined_row in zip(src["targets"], joined["targets"]):
            with tempfile.TemporaryDirectory(prefix="fd-pb2-diag-") as tmp:
                rows.append(diagnose_target(src_row, joined_row, archive, binary_path.resolve(),
                                            policy, gaps_cli, stage_timeout, Path(tmp),
                                            known_paths))
    diag = {"schema": audit.SCHEMA, "count": len(rows), **digests,
            "hetero_method": HETERO_METHOD, "targets": rows}
    audit.build_report(diag, src, source_path, {
        "joint_prep_manifest_sha256": digests["joint_prep_manifest_sha256"],
        "binary_sha256": digests["binary_sha256"]})  # schema self-check before writing
    with out_path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(diag, indent=2, sort_keys=True) + "\n")
    return diag


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--joint-prep-manifest", type=Path, required=True,
                        help="joined prepare_posebusters_v2 --native-prep manifest")
    parser.add_argument("--ferrumdock", type=Path, required=True)
    parser.add_argument("--stage-timeout", type=int, default=DEFAULT_TIMEOUT,
                        help=f"seconds per CLI stage (1..{MAX_TIMEOUT})")
    parser.add_argument("--out", type=Path, required=True,
                        help="exclusive-create diagnostics JSON path")
    args = parser.parse_args()
    diag = collect(args.source_manifest, args.archive, args.joint_prep_manifest,
                   args.ferrumdock, args.out, args.stage_timeout)
    counts = {s: {} for s in audit.STAGES}
    for row in diag["targets"]:
        for s in audit.STAGES:
            st = row[s]["status"]
            counts[s][st] = counts[s].get(st, 0) + 1
    print(json.dumps({"targets": diag["count"], "stage_status": counts}, sort_keys=True))


if __name__ == "__main__":
    main()
