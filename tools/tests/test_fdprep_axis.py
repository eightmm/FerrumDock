"""Policy and pinned-Meeko tests for tools/fdprep_axis.py."""

import importlib.metadata
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

SPEC = importlib.util.spec_from_file_location(
    "fdprep_axis", Path(__file__).resolve().parents[1] / "fdprep_axis.py"
)
AXIS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AXIS)

PINNED = {"rdkit": "2026.9.3", "meeko": "0.8.0"}


def _has_pinned_chem() -> bool:
    try:
        return all(
            importlib.metadata.version(pkg) == expected
            for pkg, expected in PINNED.items()
        )
    except importlib.metadata.PackageNotFoundError:
        return False


class _FakeAtom:
    def __init__(self, idx, atomic_num):
        self._idx = idx
        self._atomic_num = atomic_num
        self._neighbors = []

    def GetIdx(self):
        return self._idx

    def GetAtomicNum(self):
        return self._atomic_num

    def GetNeighbors(self):
        return list(self._neighbors)


class _FakeBond:
    def __init__(self, order, in_ring=False, aromatic=False):
        self._order = float(order)
        self._in_ring = in_ring
        self._aromatic = aromatic

    def GetBondTypeAsDouble(self):
        return self._order

    def IsInRing(self):
        return self._in_ring

    def GetIsAromatic(self):
        return self._aromatic


class _FakeMol:
    def __init__(self, atomic_nums, bonds):
        self._atoms = [_FakeAtom(i, z) for i, z in enumerate(atomic_nums)]
        self._bonds = {}
        for a, b, order, in_ring, aromatic in bonds:
            key = (a, b) if a < b else (b, a)
            self._bonds[key] = _FakeBond(order, in_ring=in_ring, aromatic=aromatic)
            self._atoms[a]._neighbors.append(self._atoms[b])
            self._atoms[b]._neighbors.append(self._atoms[a])

    def GetNumAtoms(self):
        return len(self._atoms)

    def GetAtomWithIdx(self, idx):
        return self._atoms[idx]

    def GetBondBetweenAtoms(self, a, b):
        key = (a, b) if a < b else (b, a)
        return self._bonds.get(key)


def _make_setup_atoms(atomic_nums):
    return [
        SimpleNamespace(
            index=i,
            atomic_num=z,
            coord=(float(i), 0.5 * i, -0.25 * i),
            atom_type="C" if z == 6 else "N" if z == 7 else "HD",
            charge=0.01 * i,
            is_ignore=(z == 1),
        )
        for i, z in enumerate(atomic_nums)
    ]


def _make_prep_class(
    atomic_nums,
    bond_rotatable,
    inactive_rotatable=frozenset(),
    *,
    mutate_on_second_call=None,
    recorded_calls=None,
):
    """Build a minimal MoleculePreparation-like class with realistic calc_flex."""
    call_counter = {"n": 0}

    class FakePrep:
        def __init__(self, rigid_macrocycles=False):
            self.rigid_macrocycles = rigid_macrocycles
            if recorded_calls is not None:
                recorded_calls.append(rigid_macrocycles)

        def calc_flex(self, setup):
            call_counter["n"] += 1
            active_edges = sorted(
                edge
                for edge, info in setup.bond_info.items()
                if info.rotatable and edge not in inactive_rotatable
            )
            rbc = {}
            for idx, (a, b) in enumerate(active_edges):
                rbc[(idx, idx + 1)] = (a, b)
                rbc[(idx + 1, idx)] = (b, a)
            setup.flexibility_model = {"rigid_body_connectivity": rbc}
            for edge, info in setup.bond_info.items():
                if edge not in active_edges:
                    info.rotatable = False
            if mutate_on_second_call is not None and call_counter["n"] >= 2:
                mutate_on_second_call(setup)

        def prepare(self, mol):
            setup = SimpleNamespace(
                mol=mol,
                atoms=_make_setup_atoms(atomic_nums),
                bond_info={
                    edge: SimpleNamespace(rotatable=rot)
                    for edge, rot in bond_rotatable.items()
                },
                flexibility_model=None,
            )
            self.calc_flex(setup)
            return [setup]

    return FakePrep


class PolicyUnitTests(unittest.TestCase):
    def test_substitutes_active_internal_alkyne_to_lower_index_single(self):
        # 0(C) - 1(C) - 2(C) # 3(C) - 4(C) - 5(C)
        # Active axes originally: (0, 1) [other], (2, 3) [triple], (4, 5) [other]
        # Adjacent singles (1, 2) and (3, 4) are rigidified by Meeko.
        mol = _FakeMol(
            [6, 6, 6, 6, 6, 6],
            [
                (0, 1, 1, False, False),
                (1, 2, 1, False, False),
                (2, 3, 3, False, False),
                (3, 4, 1, False, False),
                (4, 5, 1, False, False),
            ],
        )
        calls = []
        prep_cls = _make_prep_class(
            [6, 6, 6, 6, 6, 6],
            {
                (0, 1): True,
                (1, 2): False,
                (2, 3): True,
                (3, 4): False,
                (4, 5): True,
            },
            recorded_calls=calls,
        )
        orig_calc_flex = prep_cls.calc_flex

        setup, changes = AXIS.prepare_setup(mol, prep_cls, rigid_macrocycles=True)

        self.assertEqual(changes, [((2, 3), (1, 2))])
        self.assertEqual(AXIS._active_axes(setup), {(0, 1), (1, 2), (4, 5)})
        self.assertFalse(setup.bond_info[(2, 3)].rotatable)
        self.assertTrue(setup.bond_info[(1, 2)].rotatable)
        self.assertEqual(calls, [True, True])
        self.assertIs(prep_cls.calc_flex, orig_calc_flex)

    def test_uses_lower_index_carbon_even_when_indices_are_non_monotonic(self):
        # 5(C) - 1(C) # 3(C) - 0(C)
        # Lower-index alkyne carbon is 1 (1 < 3), its other neighbor is 5 -> (1, 5)
        mol = _FakeMol(
            [6, 6, 6, 6, 6, 6],
            [
                (5, 1, 1, False, False),
                (1, 3, 3, False, False),
                (3, 0, 1, False, False),
            ],
        )
        prep_cls = _make_prep_class(
            [6, 6, 6, 6, 6, 6],
            {(1, 5): False, (1, 3): True, (0, 3): False},
        )
        setup, changes = AXIS.prepare_setup(mol, prep_cls, rigid_macrocycles=False)
        self.assertEqual(changes, [((1, 3), (1, 5))])
        self.assertEqual(AXIS._active_axes(setup), {(1, 5)})

    def test_inactive_pre_tree_triple_is_not_substituted(self):
        # Mirrors 8G0V_YHT: triple bond is rotatable pre-tree, dropped by calc_flex.
        mol = _FakeMol(
            [6, 6, 6, 6],
            [
                (0, 1, 1, False, False),
                (1, 2, 3, False, False),
                (2, 3, 1, False, False),
            ],
        )
        calls = []
        prep_cls = _make_prep_class(
            [6, 6, 6, 6],
            {(0, 1): False, (1, 2): True, (2, 3): False},
            inactive_rotatable=frozenset({(1, 2)}),
            recorded_calls=calls,
        )
        setup, changes = AXIS.prepare_setup(mol, prep_cls, rigid_macrocycles=True)
        self.assertEqual(changes, [])
        self.assertEqual(AXIS._active_axes(setup), set())
        self.assertEqual(calls, [True])

    def test_ineligible_triple_axes_are_not_substituted(self):
        cases = [
            # Heteroatom triple bond: C - C # N - C
            (
                "heteroatom",
                [6, 6, 7, 6],
                [
                    (0, 1, 1, False, False),
                    (1, 2, 3, False, False),
                    (2, 3, 1, False, False),
                ],
            ),
            # Ring triple bond
            (
                "ring_triple",
                [6, 6, 6, 6],
                [
                    (0, 1, 1, False, False),
                    (1, 2, 3, True, False),
                    (2, 3, 1, False, False),
                ],
            ),
            # Terminal carbon on lower-index side (neighbor is H)
            (
                "terminal_lower",
                [1, 6, 6, 6],
                [
                    (0, 1, 1, False, False),
                    (1, 2, 3, False, False),
                    (2, 3, 1, False, False),
                ],
            ),
            # Terminal carbon on higher-index side (neighbor is H)
            (
                "terminal_upper",
                [6, 6, 6, 1],
                [
                    (0, 1, 1, False, False),
                    (1, 2, 3, False, False),
                    (2, 3, 1, False, False),
                ],
            ),
            # Adjacent bond on lower-index carbon is in a ring
            (
                "adjacent_in_ring",
                [6, 6, 6, 6],
                [
                    (0, 1, 1, True, False),
                    (1, 2, 3, False, False),
                    (2, 3, 1, False, False),
                ],
            ),
            # Adjacent bond on lower-index carbon is aromatic
            (
                "adjacent_aromatic",
                [6, 6, 6, 6],
                [
                    (0, 1, 1, False, True),
                    (1, 2, 3, False, False),
                    (2, 3, 1, False, False),
                ],
            ),
            # Adjacent bond on lower-index carbon is double
            (
                "adjacent_double",
                [6, 6, 6, 6],
                [
                    (0, 1, 2, False, False),
                    (1, 2, 3, False, False),
                    (2, 3, 1, False, False),
                ],
            ),
        ]
        for label, atomic_nums, bonds in cases:
            with self.subTest(case=label):
                mol = _FakeMol(atomic_nums, bonds)
                prep_cls = _make_prep_class(
                    atomic_nums,
                    {(0, 1): False, (1, 2): True, (2, 3): False},
                )
                setup, changes = AXIS.prepare_setup(mol, prep_cls, rigid_macrocycles=True)
                self.assertEqual(changes, [])
                self.assertEqual(AXIS._active_axes(setup), {(1, 2)})

    def test_multiple_alkynes_and_conflicting_replacement(self):
        # Non-conflicting conjugated diyne: 0-1#2-3#4-5
        mol_ok = _FakeMol(
            [6, 6, 6, 6, 6, 6],
            [
                (0, 1, 1, False, False),
                (1, 2, 3, False, False),
                (2, 3, 1, False, False),
                (3, 4, 3, False, False),
                (4, 5, 1, False, False),
            ],
        )
        prep_ok = _make_prep_class(
            [6, 6, 6, 6, 6, 6],
            {
                (0, 1): False,
                (1, 2): True,
                (2, 3): False,
                (3, 4): True,
                (4, 5): False,
            },
        )
        setup, changes = AXIS.prepare_setup(mol_ok, prep_ok, rigid_macrocycles=True)
        self.assertEqual(changes, [((1, 2), (0, 1)), ((3, 4), (2, 3))])
        self.assertEqual(AXIS._active_axes(setup), {(0, 1), (2, 3)})

        # Conflicting diyne numbering: 0-2#1-3#4-5
        # Both (1, 2) and (3, 4) target (1, 3).
        mol_bad = _FakeMol(
            [6, 6, 6, 6, 6, 6],
            [
                (0, 2, 1, False, False),
                (2, 1, 3, False, False),
                (1, 3, 1, False, False),
                (3, 4, 3, False, False),
                (4, 5, 1, False, False),
            ],
        )
        prep_bad = _make_prep_class(
            [6, 6, 6, 6, 6, 6],
            {
                (0, 2): False,
                (1, 2): True,
                (1, 3): False,
                (3, 4): True,
                (4, 5): False,
            },
        )
        with self.assertRaisesRegex(ValueError, "conflicting alkyne axis substitution"):
            AXIS.prepare_setup(mol_bad, prep_bad, rigid_macrocycles=True)

    def test_detects_unexpected_axis_or_atom_changes(self):
        mol = _FakeMol(
            [6, 6, 6, 6],
            [
                (0, 1, 1, False, False),
                (1, 2, 3, False, False),
                (2, 3, 1, False, False),
            ],
        )
        base_bonds = {(0, 1): False, (1, 2): True, (2, 3): False}

        mutations = [
            (
                "extra_axis",
                lambda s: s.flexibility_model["rigid_body_connectivity"].update(
                    {(9, 10): (2, 3)}
                ),
                "unexpected axes",
            ),
            (
                "atom_index",
                lambda s: setattr(s.atoms[0], "index", 99),
                "altered setup atom",
            ),
            (
                "atomic_num",
                lambda s: setattr(s.atoms[0], "atomic_num", 7),
                "altered setup atom",
            ),
            (
                "coord",
                lambda s: setattr(s.atoms[0], "coord", (9.0, 0.0, 0.0)),
                "altered setup atom",
            ),
            (
                "atom_type",
                lambda s: setattr(s.atoms[0], "atom_type", "A"),
                "altered setup atom",
            ),
            (
                "charge",
                lambda s: setattr(s.atoms[0], "charge", 0.5),
                "altered setup atom",
            ),
            (
                "is_ignore",
                lambda s: setattr(s.atoms[0], "is_ignore", True),
                "altered setup atom",
            ),
        ]
        for label, mutator, pattern in mutations:
            with self.subTest(mutation=label):
                prep_cls = _make_prep_class(
                    [6, 6, 6, 6],
                    base_bonds,
                    mutate_on_second_call=mutator,
                )
                orig_calc_flex = prep_cls.calc_flex
                with self.assertRaisesRegex(ValueError, pattern):
                    AXIS.prepare_setup(mol, prep_cls, rigid_macrocycles=True)
                self.assertIs(prep_cls.calc_flex, orig_calc_flex)

    def test_rejects_non_single_setup_count(self):
        class EmptyPrep:
            def __init__(self, rigid_macrocycles=False):
                pass

            def prepare(self, mol):
                return []

        mol = _FakeMol([6], [])
        with self.assertRaisesRegex(ValueError, "expected one ligand setup"):
            AXIS.prepare_setup(mol, EmptyPrep, rigid_macrocycles=False)


@unittest.skipUnless(_has_pinned_chem(), "requires pinned rdkit 2026.9.3 and meeko 0.8.0")
class PinnedMeekoIntegrationTests(unittest.TestCase):
    def _embed(self, smiles):
        from rdkit import Chem
        from rdkit.Chem import AllChem

        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        self.assertEqual(AllChem.EmbedMolecule(mol, randomSeed=42), 0)
        return mol

    def test_internal_alkyne_real_meeko_and_pdbqt_branches(self):
        from meeko import MoleculePreparation, PDBQTWriterLegacy

        orig_calc_flex = MoleculePreparation.calc_flex
        for smiles, expected_change in [
            ("CCC#CCC", [((2, 3), (1, 2))]),
            ("c1ccccc1C#Cc2ccccc2", [((6, 7), (5, 6))]),
            ("CCC#CC#CCC", [((2, 3), (1, 2)), ((4, 5), (3, 4))]),
        ]:
            with self.subTest(smiles=smiles):
                mol = self._embed(smiles)
                orig, = MoleculePreparation(rigid_macrocycles=True).prepare(mol)
                orig_axes = AXIS._active_axes(orig)

                setup, changes = AXIS.prepare_setup(
                    mol, MoleculePreparation, rigid_macrocycles=True
                )
                self.assertEqual(changes, expected_change)
                self.assertEqual(len(AXIS._active_axes(setup)), len(orig_axes))
                self.assertEqual(AXIS._atom_signature(setup), AXIS._atom_signature(orig))
                self.assertIs(MoleculePreparation.calc_flex, orig_calc_flex)

                text, ok, err = PDBQTWriterLegacy.write_string(setup)
                self.assertTrue(ok, err)
                branches = [
                    line for line in text.splitlines() if line.startswith("BRANCH")
                ]
                self.assertEqual(len(branches), len(orig_axes))
                for edge in AXIS._active_axes(setup):
                    bond = mol.GetBondBetweenAtoms(*edge)
                    self.assertEqual(bond.GetBondTypeAsDouble(), 1.0)
                    self.assertFalse(bond.IsInRing())
                    self.assertFalse(bond.GetIsAromatic())

    def test_terminal_alkyne_and_ordinary_ligand_unchanged(self):
        from meeko import MoleculePreparation, PDBQTWriterLegacy

        for smiles in ("c1ccccc1C#C", "CCCCO"):
            with self.subTest(smiles=smiles):
                mol = self._embed(smiles)
                orig, = MoleculePreparation(rigid_macrocycles=True).prepare(mol)
                orig_text, ok, err = PDBQTWriterLegacy.write_string(orig)
                self.assertTrue(ok, err)

                setup, changes = AXIS.prepare_setup(
                    mol, MoleculePreparation, rigid_macrocycles=True
                )
                self.assertEqual(changes, [])
                self.assertEqual(AXIS._active_axes(setup), AXIS._active_axes(orig))
                text, ok, err = PDBQTWriterLegacy.write_string(setup)
                self.assertTrue(ok, err)
                self.assertEqual(text, orig_text)

    def test_renumbered_internal_alkyne_selects_lower_index_carbon(self):
        from rdkit import Chem
        from meeko import MoleculePreparation

        mol = self._embed("CCC#CCC")
        # Reverse heavy atom order: original (0,1,2,3,4,5) -> (5,4,3,2,1,0)
        order = list(range(mol.GetNumAtoms()))
        order[:6] = [5, 4, 3, 2, 1, 0]
        renumbered = Chem.RenumberAtoms(mol, order)

        setup, changes = AXIS.prepare_setup(
            renumbered, MoleculePreparation, rigid_macrocycles=True
        )
        self.assertEqual(changes, [((2, 3), (1, 2))])
        self.assertEqual(AXIS._active_axes(setup), {(1, 2)})
