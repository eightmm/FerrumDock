"""Reusable active internal-alkyne rotation-axis policy for pinned Meeko.

Implements the PoseBusters v2 active-axis policy documented in
benchmarks/posebusters_v2/POSE_INVENTORY.md without global monkey-patching.
"""

from __future__ import annotations


def _canonical_edge(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


def _active_axes(setup) -> set[tuple[int, int]]:
    flex_model = getattr(setup, "flexibility_model", None)
    if not isinstance(flex_model, dict) or "rigid_body_connectivity" not in flex_model:
        raise ValueError("Meeko setup is missing flexibility_model['rigid_body_connectivity']")
    return {
        _canonical_edge(a, b)
        for a, b in flex_model["rigid_body_connectivity"].values()
    }


def _atom_signature(setup) -> list[tuple]:
    return [
        (
            atom.index,
            atom.atomic_num,
            tuple(float(v) for v in atom.coord),
            atom.atom_type,
            atom.charge,
            bool(atom.is_ignore),
        )
        for atom in setup.atoms
    ]


def _plan_alkyne_substitutions(
    mol, setup, active_axes: set[tuple[int, int]]
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    num_atoms = mol.GetNumAtoms()
    changes: list[tuple[tuple[int, int], tuple[int, int]]] = []
    used_replacements: set[tuple[int, int]] = set()

    for edge in sorted(active_axes):
        i, j = edge
        if not (0 <= i < num_atoms and 0 <= j < num_atoms):
            continue
        bond = mol.GetBondBetweenAtoms(i, j)
        if bond is None or bond.GetBondTypeAsDouble() != 3:
            continue
        if bond.IsInRing() or bond.GetIsAromatic():
            continue

        atom_i = mol.GetAtomWithIdx(i)
        atom_j = mol.GetAtomWithIdx(j)
        if atom_i.GetAtomicNum() != 6 or atom_j.GetAtomicNum() != 6:
            continue

        others_i = [n for n in atom_i.GetNeighbors() if n.GetIdx() != j]
        others_j = [n for n in atom_j.GetNeighbors() if n.GetIdx() != i]
        if len(others_i) != 1 or len(others_j) != 1:
            continue
        if others_i[0].GetAtomicNum() <= 1 or others_j[0].GetAtomicNum() <= 1:
            continue

        other = others_i[0].GetIdx()
        replacement = _canonical_edge(other, i)
        adj = mol.GetBondBetweenAtoms(*replacement)
        if (
            adj is None
            or adj.GetBondTypeAsDouble() != 1
            or adj.IsInRing()
            or adj.GetIsAromatic()
        ):
            continue

        if edge not in setup.bond_info or replacement not in setup.bond_info:
            raise ValueError(
                f"alkyne axis substitution {edge} -> {replacement} missing from setup.bond_info"
            )
        if replacement in active_axes or setup.bond_info[replacement].rotatable:
            raise ValueError(
                f"alkyne replacement bond {replacement} for {edge} is already active or rotatable"
            )
        if replacement in used_replacements:
            raise ValueError(
                f"conflicting alkyne axis substitution onto {replacement}"
            )
        used_replacements.add(replacement)
        changes.append((edge, replacement))

    return changes


def prepare_setup(mol, preparation_class, rigid_macrocycles: bool = False):
    """Prepare a single Meeko setup, substituting active internal-alkyne triple axes.

    Only triple bonds present in the original final rigid-body connectivity
    between two internal non-ring carbons are substituted, each onto the
    adjacent non-ring non-aromatic single bond at its lower-index carbon.

    Returns ``(setup, changes)`` where ``changes`` is a list of
    ``((old_i, old_j), (new_i, new_j))`` 0-based canonical atom-index pairs.
    """
    setups = preparation_class(rigid_macrocycles=rigid_macrocycles).prepare(mol)
    if len(setups) != 1:
        raise ValueError("expected one ligand setup")
    original = setups[0]

    original_axes = _active_axes(original)
    changes = _plan_alkyne_substitutions(mol, original, original_axes)
    if not changes:
        return original, []

    original_signature = _atom_signature(original)
    applied = False

    class _ActiveAlkynePreparation(preparation_class):
        def calc_flex(self, setup, *args, **kwargs):
            nonlocal applied
            if applied:
                raise ValueError(
                    "calc_flex invoked more than once during alkyne substitution"
                )
            for old, new in changes:
                if old not in setup.bond_info or new not in setup.bond_info:
                    raise ValueError(
                        f"alkyne axis substitution {old} -> {new} missing from setup.bond_info"
                    )
                if not setup.bond_info[old].rotatable:
                    raise ValueError(
                        f"expected active alkyne bond {old} to be rotatable before calc_flex"
                    )
                if setup.bond_info[new].rotatable:
                    raise ValueError(
                        f"expected replacement bond {new} to be non-rotatable before calc_flex"
                    )
                setup.bond_info[old].rotatable = False
                setup.bond_info[new].rotatable = True
            applied = True
            return super().calc_flex(setup, *args, **kwargs)

    adjusted_setups = _ActiveAlkynePreparation(
        rigid_macrocycles=rigid_macrocycles
    ).prepare(mol)
    if len(adjusted_setups) != 1:
        raise ValueError("expected one ligand setup")
    if not applied:
        raise ValueError("preparation_class did not invoke calc_flex")
    adjusted = adjusted_setups[0]

    expected_axes = (original_axes - {old for old, _ in changes}) | {
        new for _, new in changes
    }
    adjusted_axes = _active_axes(adjusted)
    if len(expected_axes) != len(original_axes) or adjusted_axes != expected_axes:
        raise ValueError(
            f"alkyne axis substitution changed unexpected axes: "
            f"expected {sorted(expected_axes)}, got {sorted(adjusted_axes)}"
        )
    if _atom_signature(adjusted) != original_signature:
        raise ValueError(
            "alkyne axis substitution altered setup atom identity, coordinates, "
            "atom type, charge, or ignore state"
        )
    for old, new in changes:
        if adjusted.bond_info[old].rotatable:
            raise ValueError(f"substituted alkyne bond {old} remained rotatable")
        if not adjusted.bond_info[new].rotatable:
            raise ValueError(f"replacement bond {new} is not rotatable after calc_flex")

    return adjusted, changes
