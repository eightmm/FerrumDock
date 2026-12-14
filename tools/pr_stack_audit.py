"""Read-only developer audit of open GitHub PR stacks (no merge decisions)."""
import argparse
import json
from pathlib import Path


def audit(rows, target="main"):
    """Accept the REST pulls array or --paginate --slurp array of pages."""
    if not isinstance(rows, list):
        raise ValueError("expected a PR list")
    if rows and all(isinstance(page, list) for page in rows):
        rows = [row for page in rows for row in page]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("expected PR objects")
    nodes, heads = {}, {}
    for row in rows:
        if row.get("state") != "open":
            raise ValueError("snapshot must contain only open PRs")
        n = row["number"]
        if type(n) is not int or n <= 0 or n in nodes:
            raise ValueError(f"invalid or duplicate PR number: {n}")
        refs = []
        for side in ("head", "base"):
            ref = row[side]
            repo = (ref.get("repo") or {}).get("full_name")
            if not repo or not ref.get("ref") or not ref.get("sha"):
                raise ValueError(f"#{n}: missing {side} identity")
            refs.append((repo.casefold(), ref["ref"], ref["sha"]))
        head, base = refs
        if head[:2] in heads:
            raise ValueError(f"duplicate head: {head[:2]}")
        heads[head[:2]] = n
        nodes[n] = (row, head, base)
    report = {}
    for n, (row, head, base) in nodes.items():
        parent = heads.get(base[:2])
        kind = "stacked" if parent is not None else (
            "root" if base[1] == target else "unresolved_base")
        report[n] = {"number": n, "draft": row["draft"], "head": head[1],
                     "head_sha": head[2], "base": base[1], "base_sha": base[2],
                     "parent": parent, "kind": kind,
                     "parent_head_matches_base": None if parent is None else
                     base[2] == nodes[parent][1][2]}
    # Iterative traversal: no recursion limit on long stacks.
    depths = {}
    for n in sorted(report):
        chain, visited, current = [], set(), n
        while current not in depths and current is not None:
            if current in visited:
                raise ValueError(f"cycle in PR stack at #{current}")
            visited.add(current)
            chain.append(current)
            current = report[current]["parent"]
        depth = depths.get(current, -1)
        for member in reversed(chain):
            if report[member]["kind"] == "unresolved_base" or depth is None:
                depth = None
            else:
                depth += 1
            depths[member] = depth
    for n, row in report.items():
        row["depth"] = depths[n]
    return {"schema": "fd-pr-stack-audit/1", "target": target,
            "count": len(report), "prs": [report[n] for n in sorted(report)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--target", default="main")
    args = parser.parse_args()
    try:
        report = audit(json.loads(args.snapshot.read_text(encoding="utf-8")), args.target)
    except (ValueError, KeyError, TypeError, AttributeError, OSError) as error:
        parser.exit(2, f"invalid PR snapshot: {error}\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
