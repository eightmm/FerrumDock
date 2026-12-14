"""Freeze the official PoseBusters v2 roster and source-file identities.

Benchmark tooling only; no network, extraction, docking, or chemistry changes.
Use the author-supplied roster, not a locally selected subset.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

ARCHIVE_MD5 = "f004ac7c4e68317b5348497d2bb6bee6"
ARCHIVE_URL = "https://zenodo.org/records/8278563/files/posebusters_paper_data.zip"
ROSTER_URL = (
    "https://github.com/maabuu/posebusters/files/14516485/"
    "posebusters_pdb_ccd_ids.txt"
)
ID_RE = re.compile(r"[0-9][A-Z0-9]{3}_[A-Z0-9]{1,5}", re.ASCII)
ROLES = {
    "receptor": "_protein.pdb",
    "reference": "_ligand.sdf",
    "references": "_ligands.sdf",
    "start": "_ligand_start_conf.sdf",
}


def digest_file(path, algorithm):
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_roster(raw, count=308):
    ids = []
    for line in raw.decode("utf-8-sig").splitlines():
        entry = line.strip().upper()
        if not entry:
            continue
        if not ID_RE.fullmatch(entry):
            raise ValueError(f"invalid official roster identifier: {entry!r}")
        ids.append(entry)
    if len(ids) != count or len(set(ids)) != count:
        raise ValueError(f"expected {count} distinct identifiers")
    return sorted(ids)


def panel_pdb_ids(path):
    doc = json.loads(path.read_text(encoding="utf-8"))
    rows = doc["targets"]
    if not isinstance(rows, dict):
        raise ValueError("expected existing panel target dictionary")
    ids = {str(row["pdb_id"]).upper() for row in rows.values()}
    if any(not re.fullmatch(r"[0-9][A-Z0-9]{3}", item) for item in ids):
        raise ValueError("invalid existing-panel PDB ID")
    return ids


def index_archive(archive, ids, exposed):
    # Read only identified members; never extract an untrusted archive path.
    wanted = {item.lower() + suffix: (item, role)
              for item in ids for role, suffix in ROLES.items()}
    found = {item: {} for item in ids}
    for info in archive.infolist():
        if info.is_dir():
            continue
        path = PurePosixPath(info.filename)
        match = wanted.get(path.name.lower())
        if match is None:
            continue
        item, role = match
        if role in found[item]:
            raise ValueError(f"ambiguous archive member: {item} {role}")
        if path.is_absolute() or ".." in path.parts or "\\" in info.filename:
            raise ValueError(f"invalid source path: {info.filename}")
        if info.file_size == 0 or info.file_size > 32 * 1024 * 1024:
            raise ValueError(f"invalid source size: {info.filename}")
        digest = hashlib.sha256()
        with archive.open(info) as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        found[item][role] = {
            "member": info.filename, "sha256": digest.hexdigest(),
            "bytes": info.file_size,
        }
    rows = []
    for item in ids:
        pdb, ccd = item.split("_", 1)
        files = found[item]
        missing = sorted(set(ROLES) - files.keys())
        if len({PurePosixPath(f["member"]).parent for f in files.values()}) > 1:
            raise ValueError(f"source members in multiple directories: {item}")
        rows.append({
            "target_id": item, "pdb_id": pdb, "ccd_id": ccd,
            "source_status": "missing_source" if missing else "indexed",
            "missing_roles": missing, "files": files,
            "exact_pdb_overlap": pdb in exposed,
        })
    return rows


def make_manifest(archive_path, roster_path, panel_path):
    if digest_file(archive_path, "md5") != ARCHIVE_MD5:
        raise ValueError("archive does not match the Zenodo published MD5")
    raw = roster_path.read_bytes()
    ids = parse_roster(raw)
    exposed = panel_pdb_ids(panel_path)
    with ZipFile(archive_path) as archive:
        rows = index_archive(archive, ids, exposed)
    return {
        "schema": "fd-posebusters-v2-source-v1",
        "dataset": "PoseBusters v2 (published 308)",
        "license": "CC-BY-4.0",
        "citation": "https://doi.org/10.1039/D3SC04185A",
        "archive": {"url": ARCHIVE_URL, "md5": ARCHIVE_MD5,
                    "sha256": digest_file(archive_path, "sha256")},
        "roster": {"url": ROSTER_URL, "sha256": hashlib.sha256(raw).hexdigest(),
                   "count": len(ids),
                   "verification": "operator-supplied author roster; inspect provenance before freeze"},
        "overlap_panel_sha256": digest_file(panel_path, "sha256"),
        "summary": {
            "planned": len(rows),
            "indexed": sum(r["source_status"] == "indexed" for r in rows),
            "exact_pdb_overlap": sum(r["exact_pdb_overlap"] for r in rows),
        },
        "targets": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--existing-panel", type=Path,
                        default=Path("benchmarks/panel_v2/manifest.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = make_manifest(args.archive, args.roster, args.existing_panel)
    # Exclusive creation: never overwrite a frozen roster.
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(manifest["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
